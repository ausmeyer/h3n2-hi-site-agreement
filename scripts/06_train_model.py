#!/usr/bin/env python3
"""Train Neher/Bedford HA1 models with in-split reference titers, exact-HA1 CV, and full baselines (Items 10-16, 34, 40)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

from common import (
    append_qc_log,
    apply_additive_effects,
    fit_additive_effects,
    get_distance_feature_cols,
    get_lightgbm_params,
    load_config,
    make_nb_target_builder,
)
from model_validation import fit_selected_model, inner_selection
from modeling_metrics import (
    assert_prediction_metric_parity,
    cluster_bootstrap_contrasts,
    compute_fold_overlap_diagnostics,
    compute_metrics,
    fit_predict_ridge,
    summarize_cv_results,
)

MODEL_PRED_COL_MAP = {
    "additive_only": "additive_only_pred",
    "temporal_only": "predicted_standardized_titer_temporal",
    "ha1_distance_only": "predicted_standardized_titer_ha1_distance",
    "ridge_site_state": "predicted_standardized_titer_ridge",
    "randomized_binary": "predicted_standardized_titer_randomized_binary",
    "shuffled_outcome": "predicted_standardized_titer_shuffled_outcome",
    "binary_site": "predicted_standardized_titer_binary",
    "site_state": "predicted_standardized_titer_site_state",
    "substitution_identity": "predicted_standardized_titer_substitution",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h3n2.json")
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser.parse_args()


def fit_predict(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    selection: tuple,
    params: dict,
    categorical_cols: list[str],
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    model = fit_selected_model(X_train, y_train, params, selection, categorical_cols)
    preds = model.predict(X_val)
    return model, preds


def prepare_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category")
    return X


def get_site_state_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    change_cols = sorted(
        [c for c in df.columns if c.startswith("change_")],
        key=lambda c: int(c.split("_")[1]),
    )
    virus_aa_cols = sorted(
        [c for c in df.columns if re.fullmatch(r"[A-Z]\d+", c)],
        key=lambda c: (int(c[1:]), c[0]),
    )
    serum_aa_cols = sorted(
        [c for c in df.columns if re.fullmatch(r"\d+[A-Z]", c)],
        key=lambda c: (int(c[:-1]), c[-1]),
    )
    return change_cols, virus_aa_cols, serum_aa_cols


def fit_split_additive(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    serum_col: str,
    virus_col: str | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    additive = fit_additive_effects(
        df=train_df,
        target_col=target_col,
        virus_col=virus_col,
        serum_col=serum_col,
    )
    train_base = apply_additive_effects(
        train_df,
        serum_col=serum_col,
        virus_col=virus_col,
        intercept=float(additive["intercept"]),
        serum_effects=additive["serum_effects"],
        virus_effects=additive["virus_effects"],
    )
    val_base = apply_additive_effects(
        val_df,
        serum_col=serum_col,
        virus_col=virus_col,
        intercept=float(additive["intercept"]),
        serum_effects=additive["serum_effects"],
        virus_effects=additive["virus_effects"],
    )
    return train_base, val_base, additive


def run_models_for_split(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    df_binary: pd.DataFrame,
    df_substitution: pd.DataFrame,
    params: dict,
    rng: np.random.Generator,
    distance_cols: list[str],
    group_col: str = "virus_ha1_sequence",
    log_titer_col: str = "log2_titer",
    homologous_agg: str = "max",
    homologous_fallback: str = "max_observed",
    include_virus_offset: bool = True,
    include_extra_baselines: bool = True,
    allow_group_overlap: bool = False,
    reference_rule: str = "uncensored",
) -> tuple[list[dict[str, object]], pd.DataFrame, dict[str, int]]:
    target_col = "_split_standardized_titer"
    serum_col = "serumIsolate"
    virus_col = "virus_strain_matched" if include_virus_offset else None

    change_cols, virus_aa_cols, serum_aa_cols = get_site_state_columns(df_binary)
    sub_cols = sorted([c for c in df_substitution.columns if c.startswith("sub_")])

    site_state_cols = change_cols + virus_aa_cols + serum_aa_cols + distance_cols
    binary_cols = change_cols + distance_cols
    substitution_cols = sub_cols + distance_cols
    temporal_cols = ["temporal_distance"]
    ha1_dist_cols = (["ha1_mismatch_count"] if "ha1_mismatch_count" in df_binary.columns else []) + distance_cols

    train_bin = df_binary.iloc[train_idx].copy()
    val_bin = df_binary.iloc[val_idx].copy()
    train_sub = df_substitution.iloc[train_idx].copy()
    val_sub = df_substitution.iloc[val_idx].copy()

    # Item 10: compute reference titers strictly from training split raw log2 titers!
    target_builder = make_nb_target_builder(
        serum_col=serum_col,
        serum_strain_col="serum_strain_matched",
        virus_strain_col="virus_strain_matched",
        log_titer_col=log_titer_col,
        homologous_agg=homologous_agg,
        homologous_fallback=homologous_fallback,
        reference_rule=reference_rule,
    )
    y_train, y_val, _, val_ref, _, val_sources = target_builder(train_bin, val_bin)
    train_bin[target_col] = y_train
    val_bin[target_col] = y_val
    scorable_mask = np.isfinite(y_val)

    diag = compute_fold_overlap_diagnostics(
        train_df=train_bin,
        val_df=val_bin,
        val_sources=val_sources,
        group_col=group_col,
        ref_id_col=serum_col,
        ref_ha1_col="serum_ha1_sequence" if "serum_ha1_sequence" in train_bin.columns else "serum_strain_matched",
        test_ha1_col="virus_ha1_sequence" if "virus_ha1_sequence" in train_bin.columns else "virus_strain_matched",
        test_name_col="virus_strain_matched",
        allow_group_overlap=allow_group_overlap,
    )
    outer_groups = train_bin[group_col]
    train_scorable = np.isfinite(y_train)
    diag["n_train_scorable"] = int(train_scorable.sum())
    train_bin = train_bin.iloc[train_scorable]
    train_sub = train_sub.iloc[train_scorable]

    train_base, val_base, additive = fit_split_additive(
        train_df=train_bin,
        val_df=val_bin,
        target_col=target_col,
        serum_col=serum_col,
        virus_col=virus_col,
    )
    y_train_corr = y_train[train_scorable] - train_base

    selection = inner_selection(
        train_bin,
        group_col=group_col,
        outer_groups=outer_groups,
        baseline_fitter=lambda a, b: fit_split_additive(a, b, target_col, serum_col, virus_col),
        target_builder=target_builder,
        target_col=target_col,
        random_state=params["random_state"],
    )

    # Clean OOF metadata (Item 40: omit ambiguous full-data corrected_titer!)
    pred_meta_cols = [
        c
        for c in [
            "virus_strain_matched",
            "serum_strain_matched",
            "serumIsolate",
            "virus_ha1_sequence",
            "serum_ha1_sequence",
            "virusYear",
            "serumYear",
            log_titer_col,
        ]
        if c in val_bin.columns
    ] + [col for col in distance_cols if col in val_bin.columns]
    pred_frame = val_bin[pred_meta_cols].copy().reset_index(drop=True)
    pred_frame["fold_reference_log2_titer"] = val_ref
    pred_frame["fold_reference_source"] = val_sources
    pred_frame["is_scorable"] = scorable_mask
    pred_frame["observed_standardized_titer"] = y_val
    pred_frame["additive_only_pred"] = val_base

    def _eval(pred_arr: np.ndarray) -> dict[str, float]:
        if not np.isfinite(pred_arr[scorable_mask]).all():
            raise ValueError("A model is missing a prediction for a scorable held-out assay.")
        return compute_metrics(y_val[scorable_mask], pred_arr[scorable_mask])

    results = []
    results.append({"model_type": "additive_only", **_eval(val_base), "best_iteration": 0})

    # Primary site-state model
    X_state_train = prepare_frame(train_bin, site_state_cols)
    X_state_val = prepare_frame(val_bin, site_state_cols)
    state_cats = [c for c in X_state_train.columns if str(X_state_train[c].dtype) == "category"]
    model_state, pred_state_corr = fit_predict(
        X_train=X_state_train,
        y_train=y_train_corr,
        X_val=X_state_val,
        selection=selection,
        params=params,
        categorical_cols=state_cats,
    )
    pred_state = val_base + pred_state_corr
    pred_frame["predicted_standardized_titer_site_state"] = pred_state
    pred_frame["predicted_residual_site_state"] = pred_state_corr
    results.append(
        {"model_type": "site_state", **_eval(pred_state), "best_iteration": int(model_state.n_estimators_)}
    )

    # Binary mismatch model
    X_bin_train = prepare_frame(train_bin, binary_cols)
    X_bin_val = prepare_frame(val_bin, binary_cols)
    bin_cats = [c for c in X_bin_train.columns if str(X_bin_train[c].dtype) == "category"]
    model_bin, pred_bin_corr = fit_predict(
        X_train=X_bin_train,
        y_train=y_train_corr,
        X_val=X_bin_val,
        selection=selection,
        params=params,
        categorical_cols=bin_cats,
    )
    pred_bin = val_base + pred_bin_corr
    pred_frame["predicted_standardized_titer_binary"] = pred_bin
    pred_frame["predicted_residual_binary"] = pred_bin_corr
    results.append(
        {"model_type": "binary_site", **_eval(pred_bin), "best_iteration": int(model_bin.n_estimators_)}
    )

    # Temporal-only baseline
    X_temp_train = prepare_frame(train_bin, temporal_cols)
    X_temp_val = prepare_frame(val_bin, temporal_cols)
    model_temp, pred_temp_corr = fit_predict(
        X_train=X_temp_train,
        y_train=y_train_corr,
        X_val=X_temp_val,
        selection=selection,
        params=params,
        categorical_cols=[],
    )
    pred_temp = val_base + pred_temp_corr
    pred_frame["predicted_standardized_titer_temporal"] = pred_temp
    results.append(
        {"model_type": "temporal_only", **_eval(pred_temp), "best_iteration": int(model_temp.n_estimators_)}
    )

    if include_extra_baselines:
        # Aggregate HA1 Hamming-distance baseline (Item 15 optional comparator)
        if "ha1_mismatch_count" in df_binary.columns:
            X_hd_train = prepare_frame(train_bin, ha1_dist_cols)
            X_hd_val = prepare_frame(val_bin, ha1_dist_cols)
            model_hd, pred_hd_corr = fit_predict(
                X_train=X_hd_train,
                y_train=y_train_corr,
                X_val=X_hd_val,
                selection=selection,
                params=params,
                categorical_cols=[],
            )
            pred_hd = val_base + pred_hd_corr
            pred_frame["predicted_standardized_titer_ha1_distance"] = pred_hd
            results.append(
                {
                    "model_type": "ha1_distance_only",
                    **_eval(pred_hd),
                    "best_iteration": int(model_hd.n_estimators_),
                }
            )

        # Leak-free Ridge regression linear baseline on site-state features (Item 15)
        ridge_alpha, pred_ridge_corr = fit_predict_ridge(
            X_train=X_state_train,
            y_train=y_train_corr,
            X_val=X_state_val,
            selection=selection,
            categorical_cols=state_cats,
        )
        pred_ridge = val_base + pred_ridge_corr
        pred_frame["predicted_standardized_titer_ridge"] = pred_ridge
        results.append(
            {
                "model_type": "ridge_site_state",
                **_eval(pred_ridge),
                "best_iteration": 0,
                "ridge_alpha": ridge_alpha,
            }
        )

        # Shuffled-outcome control: permute training residual targets, keep sequence features intact (Item 15)
        shuf_fit_idx, shuf_stop_idx, shuf_fit_y, shuf_stop_y = selection
        shuf_selection = (
            shuf_fit_idx,
            shuf_stop_idx,
            rng.permutation(shuf_fit_y),
            rng.permutation(shuf_stop_y),
        )
        y_train_shuf = rng.permutation(y_train_corr)
        model_shuf, pred_shuf_corr = fit_predict(
            X_train=X_state_train,
            y_train=y_train_shuf,
            X_val=X_state_val,
            selection=shuf_selection,
            params=params,
            categorical_cols=state_cats,
        )
        pred_shuf = val_base + pred_shuf_corr
        pred_frame["predicted_standardized_titer_shuffled_outcome"] = pred_shuf
        results.append(
            {
                "model_type": "shuffled_outcome",
                **_eval(pred_shuf),
                "best_iteration": int(model_shuf.n_estimators_),
            }
        )

    # Shuffled-feature control (permuted mismatch indicators)
    X_rand_train = X_bin_train.copy()
    X_rand_val = X_bin_val.copy()
    for col in change_cols:
        X_rand_train[col] = rng.permutation(X_rand_train[col].to_numpy())
        X_rand_val[col] = rng.permutation(X_rand_val[col].to_numpy())
    model_rand, pred_rand_corr = fit_predict(
        X_train=X_rand_train,
        y_train=y_train_corr,
        X_val=X_rand_val,
        selection=selection,
        params=params,
        categorical_cols=bin_cats,
    )
    pred_rand = val_base + pred_rand_corr
    pred_frame["predicted_standardized_titer_randomized_binary"] = pred_rand
    results.append(
        {"model_type": "randomized_binary", **_eval(pred_rand), "best_iteration": int(model_rand.n_estimators_)}
    )

    # Directed substitution model
    if sub_cols:
        X_sub_train = prepare_frame(train_sub, substitution_cols)
        X_sub_val = prepare_frame(val_sub, substitution_cols)
        sub_cats = [c for c in X_sub_train.columns if str(X_sub_train[c].dtype) == "category"]
        model_sub, pred_sub_corr = fit_predict(
            X_train=X_sub_train,
            y_train=y_train_corr,
            X_val=X_sub_val,
            selection=selection,
            params=params,
            categorical_cols=sub_cats,
        )
        pred_sub = val_base + pred_sub_corr
        pred_frame["predicted_standardized_titer_substitution"] = pred_sub
        pred_frame["predicted_residual_substitution"] = pred_sub_corr
        results.append(
            {
                "model_type": "substitution_identity",
                **_eval(pred_sub),
                "best_iteration": int(model_sub.n_estimators_),
            }
        )
    else:
        pred_frame["predicted_standardized_titer_substitution"] = np.nan
        pred_frame["predicted_residual_substitution"] = np.nan

    pred_frame["train_additive_intercept"] = float(additive["intercept"])
    return results, pred_frame, diag


def run_neher_holdouts(
    df_binary: pd.DataFrame,
    df_substitution: pd.DataFrame,
    params: dict,
    rng_seed: int,
    distance_cols: list[str],
    group_col: str,
    log_titer_col: str = "log2_titer",
    homologous_agg: str = "max",
    homologous_fallback: str = "max_observed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx_all = np.arange(len(df_binary))
    groups = df_binary[group_col].astype(str)

    split_defs = []
    rand_train, rand_test = train_test_split(idx_all, test_size=0.10, random_state=rng_seed, shuffle=True)
    split_defs.append(("random_10pct_measurements", rand_train, rand_test))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=rng_seed)
    grp_train, grp_test = next(gss.split(df_binary, groups=groups, y=None))
    assert set(groups.iloc[grp_train]).isdisjoint(set(groups.iloc[grp_test]))
    split_defs.append(("grouped_10pct_viruses", grp_train, grp_test))

    pred_parts = []
    metric_rows = []
    for split_name, train_idx, test_idx in split_defs:
        split_results, split_pred, _ = run_models_for_split(
            train_idx=train_idx,
            val_idx=test_idx,
            df_binary=df_binary,
            df_substitution=df_substitution,
            params=params,
            rng=np.random.default_rng(rng_seed),
            distance_cols=distance_cols,
            group_col=group_col,
            allow_group_overlap=split_name == "random_10pct_measurements",
            log_titer_col=log_titer_col,
            homologous_agg=homologous_agg,
            homologous_fallback=homologous_fallback,
        )
        split_pred = split_pred.reset_index(drop=True)
        split_pred["split_type"] = split_name
        pred_parts.append(split_pred)

        scorable_sub = split_pred[split_pred["is_scorable"].astype(bool)]
        for row in split_results:
            metric_rows.append(
                {
                    "split_type": split_name,
                    "model_type": row["model_type"],
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "r2": row["r2"],
                    "spearman": row["spearman"],
                    "best_iteration": row["best_iteration"],
                    "n_test_total": len(test_idx),
                    "n_test_scorable": int(len(scorable_sub)),
                    "n_test_unscorable": int(len(test_idx) - len(scorable_sub)),
                    "n_test_unique_groups": int(df_binary.iloc[test_idx][group_col].nunique()),
                    "n_test_unique_viruses": int(df_binary.iloc[test_idx]["virus_strain_matched"].nunique()),
                }
            )

    pred_df = pd.concat(pred_parts, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    assert_prediction_metric_parity(
        pred_df=pred_df,
        metrics_df=metrics_df,
        group_key_col="split_type",
        model_pred_col_map=MODEL_PRED_COL_MAP,
        obs_col="observed_standardized_titer",
        scorable_col="is_scorable",
    )
    return pred_df, metrics_df


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(cfg["output_dir"])
    subtype = cfg["subtype"]
    df_binary = pd.read_csv(out_dir / f"{subtype}_feature_matrix.csv", low_memory=False)
    df_substitution = pd.read_csv(out_dir / f"{subtype}_substitution_feature_matrix.csv", low_memory=False)

    group_col = str(cfg.get("cv_group_col", "virus_ha1_sequence"))
    if group_col not in df_binary.columns:
        raise ValueError(f"Configured cv_group_col {group_col!r} not found in feature matrix.")
    groups = df_binary[group_col].astype(str)
    n_splits = min(args.n_splits or int(cfg.get("n_splits", 5)), int(groups.nunique()))
    if n_splits < 2:
        raise ValueError("Need at least 2 unique groups for grouped CV.")

    gkf = GroupKFold(n_splits=n_splits)
    rng_seed = int(cfg.get("random_state", 42))
    params = get_lightgbm_params(rng_seed)
    distance_cols = get_distance_feature_cols(cfg)
    homologous_agg = str(cfg.get("homologous_agg", "max"))
    homologous_fallback = str(cfg.get("homologous_fallback", "max_observed"))

    results = []
    oof_parts = []
    fold_diag_rows = []
    best_iters: dict[str, list[int]] = {
        "site_state": [],
        "binary_site": [],
        "substitution_identity": [],
    }

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df_binary, groups=groups), start=1):
        split_results, pred_frame, diag = run_models_for_split(
            train_idx=train_idx,
            val_idx=val_idx,
            df_binary=df_binary,
            df_substitution=df_substitution,
            params=params,
            rng=np.random.default_rng(rng_seed + fold),
            distance_cols=distance_cols,
            group_col=group_col,
            log_titer_col="log2_titer",
            homologous_agg=homologous_agg,
            homologous_fallback=homologous_fallback,
        )
        fold_diag_rows.append({"fold": fold, "group_col": group_col, **diag})
        for row in split_results:
            row["fold"] = fold
            row["n_train"] = diag["n_train"]
            row["n_val"] = diag["n_val_scorable"]
            row["n_val_total"] = diag["n_val_total"]
            row["n_val_unscorable"] = diag["n_val_unscorable"]
            results.append(row)
            if row["model_type"] in best_iters and row["best_iteration"] > 0:
                best_iters[row["model_type"]].append(int(row["best_iteration"]))

        pred_frame["fold"] = fold
        oof_parts.append(pred_frame)

    results_df = pd.DataFrame(results)
    cv_path = out_dir / f"{subtype}_cv_results.csv"
    results_df.to_csv(cv_path, index=False)

    oof_df = pd.concat(oof_parts, ignore_index=True)
    oof_path = out_dir / f"{subtype}_oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)

    fold_diag_df = pd.DataFrame(fold_diag_rows)
    fold_diag_path = out_dir / f"{subtype}_cv_fold_diagnostics.tsv"
    fold_diag_df.to_csv(fold_diag_path, sep="\t", index=False)

    summary = summarize_cv_results(
        results_df=results_df,
        oof_df=oof_df,
        model_pred_col_map=MODEL_PRED_COL_MAP,
        obs_col="observed_standardized_titer",
        scorable_col="is_scorable",
    )
    summary_path = out_dir / f"{subtype}_cv_summary.csv"
    summary.to_csv(summary_path, index=False)

    contrasts = [
        ("site_state_vs_temporal_only", "site_state", "predicted_standardized_titer_site_state", "predicted_standardized_titer_temporal"),
        ("site_state_vs_additive_only", "site_state", "predicted_standardized_titer_site_state", "additive_only_pred"),
        ("site_state_vs_ha1_distance", "site_state", "predicted_standardized_titer_site_state", "predicted_standardized_titer_ha1_distance"),
        ("site_state_vs_ridge", "site_state", "predicted_standardized_titer_site_state", "predicted_standardized_titer_ridge"),
        ("site_state_vs_substitution", "site_state", "predicted_standardized_titer_site_state", "predicted_standardized_titer_substitution"),
        ("site_state_vs_randomized_binary", "site_state", "predicted_standardized_titer_site_state", "predicted_standardized_titer_randomized_binary"),
        ("site_state_vs_shuffled_outcome", "site_state", "predicted_standardized_titer_site_state", "predicted_standardized_titer_shuffled_outcome"),
        ("ridge_vs_temporal_only", "ridge_site_state", "predicted_standardized_titer_ridge", "predicted_standardized_titer_temporal"),
    ]
    boot_df = cluster_bootstrap_contrasts(
        oof_df=oof_df,
        group_col=group_col,
        obs_col="observed_standardized_titer",
        contrasts=contrasts,
        scorable_col="is_scorable",
        n_boot=args.n_boot,
        seed=rng_seed,
    )
    boot_path = out_dir / f"{subtype}_bootstrap_contrasts.tsv"
    boot_df.to_csv(boot_path, sep="\t", index=False)

    # Fit full-cohort models (mean CV boosting rounds) using full-cohort descriptive standardization
    full_std, _, _, _, _, _ = make_nb_target_builder(
        homologous_agg=homologous_agg,
        homologous_fallback=homologous_fallback,
    )(df_binary, df_binary)
    full_scorable = np.isfinite(full_std)
    df_full = df_binary.iloc[full_scorable].copy()
    df_full["_full_std"] = full_std[full_scorable]
    full_additive = fit_additive_effects(
        df=df_full,
        target_col="_full_std",
        virus_col="virus_strain_matched",
        serum_col="serumIsolate",
    )
    full_base = apply_additive_effects(
        df_full,
        serum_col="serumIsolate",
        virus_col="virus_strain_matched",
        intercept=float(full_additive["intercept"]),
        serum_effects=full_additive["serum_effects"],
        virus_effects=full_additive["virus_effects"],
    )
    y_full_corr = full_std[full_scorable] - full_base

    change_cols, virus_aa_cols, serum_aa_cols = get_site_state_columns(df_binary)
    sub_cols = sorted([c for c in df_substitution.columns if c.startswith("sub_")])
    site_state_cols = change_cols + virus_aa_cols + serum_aa_cols + distance_cols
    binary_cols = change_cols + distance_cols
    substitution_cols = sub_cols + distance_cols

    for model_key, feature_cols, iter_key, src_df in [
        ("site_state_model", site_state_cols, "site_state", df_binary),
        ("binary_model", binary_cols, "binary_site", df_binary),
        ("substitution_model", substitution_cols, "substitution_identity", df_substitution),
    ]:
        if not feature_cols:
            continue
        mparams = params.copy()
        if best_iters.get(iter_key):
            mparams["n_estimators"] = max(1, int(np.round(np.mean(best_iters[iter_key]))))
        X_full = prepare_frame(src_df.iloc[full_scorable], feature_cols)
        cats = [c for c in X_full.columns if str(X_full[c].dtype) == "category"]
        model = lgb.LGBMRegressor(**mparams)
        model.fit(X_full, y_full_corr, categorical_feature=cats)
        model.booster_.save_model(str(out_dir / f"{subtype}_{model_key}.txt"))

    additive_path = out_dir / f"{subtype}_additive_effects.json"
    additive_path.write_text(
        json.dumps(
            {
                "intercept": float(full_additive["intercept"]),
                "n_sera": int(full_additive["n_sera"]),
                "n_viruses": int(full_additive["n_viruses"]),
                "serum_effects": full_additive["serum_effects"],
                "virus_effects": full_additive["virus_effects"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    neher_pred, neher_metrics = run_neher_holdouts(
        df_binary=df_binary,
        df_substitution=df_substitution,
        params=params,
        rng_seed=rng_seed,
        distance_cols=distance_cols,
        group_col=group_col,
        log_titer_col="log2_titer",
        homologous_agg=homologous_agg,
        homologous_fallback=homologous_fallback,
    )
    neher_pred.to_csv(out_dir / f"{subtype}_neher_analog_predictions.csv", index=False)
    neher_metrics.to_csv(out_dir / f"{subtype}_neher_analog_metrics.csv", index=False)

    # Update cohort flow JSON with CV scoring coverage
    flow_path = out_dir / f"{subtype}_cohort_flow.json"
    flow_data = json.loads(flow_path.read_text(encoding="utf-8")) if flow_path.exists() else {}
    flow_data.update(
        {
            "cv_group_col": group_col,
            "cv_n_splits": int(n_splits),
            "cv_unique_groups": int(groups.nunique()),
            "cv_scorable_oof_rows": int(oof_df["is_scorable"].sum()),
            "cv_unscorable_oof_rows": int((~oof_df["is_scorable"]).sum()),
            "cv_homologous_ref_rows": int(fold_diag_df["n_val_homologous_ref"].sum()),
            "cv_proxy_ref_rows": int(fold_diag_df["n_val_proxy_ref"].sum()),
        }
    )
    flow_path.write_text(json.dumps(flow_data, indent=2), encoding="utf-8")

    ss_row = summary.loc[summary["model_type"] == "site_state"].iloc[0]
    lines = [
        f"Feature rows: {len(df_binary)}; CV group column: {group_col} ({groups.nunique()} distinct groups)",
        f"CV scorable OOF rows: {int(oof_df['is_scorable'].sum())}/{len(oof_df)} (unscorable={int((~oof_df['is_scorable']).sum())})",
        f"Distance feature columns: {distance_cols}",
        f"Site-state fold-mean RMSE={ss_row['rmse_fold_mean']:.4f} (SD={ss_row['rmse_fold_sd']:.4f}, pooled={ss_row['rmse_pooled_oof']:.4f}); "
        f"Spearman={ss_row['spearman_fold_mean']:.4f} (SD={ss_row['spearman_fold_sd']:.4f}, pooled={ss_row['spearman_pooled_oof']:.4f})",
        f"Site-state selected iterations per fold: {ss_row['best_iterations_per_fold']}",
        f"Prediction-to-metric parity (<1e-9): PASSED (CV and secondary holdouts)",
        f"Saved CV summary: {summary_path}",
        f"Saved fold diagnostics: {fold_diag_path}",
        f"Saved cluster-bootstrap contrasts: {boot_path}",
    ]
    append_qc_log(cfg, "06_train_model", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
