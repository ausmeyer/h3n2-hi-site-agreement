#!/usr/bin/env python3
"""Compute cross-validated SHAP summaries, context support, outcome-free controls, and collinearity diagnostics for Neher/Bedford."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from common import (
    append_qc_log,
    apply_additive_effects,
    fit_additive_effects,
    get_distance_feature_cols,
    get_lightgbm_params,
    load_config,
    make_nb_target_builder,
)
from model_validation import fit_selected_model, inner_selection, scorable_assay_folds
from modeling_metrics import compute_outcome_free_site_controls, compute_top30_collinearity_diagnostic
from paper_sites import NEHER2016_H3_SITE_ROWS, SHAH2024_H3_SITE_ROWS, WIC2023_H3_SITE_ROWS
from shap_reuse import (
    collect_site_state_reuse_stats,
    collect_substitution_reuse_stats,
    merge_reuse_stats,
    new_reuse_stats,
    reuse_stats_to_table,
)

PAPER_SITE_ROWS = NEHER2016_H3_SITE_ROWS


def add_reference_membership(df: pd.DataFrame) -> pd.DataFrame:
    neher_df = pd.DataFrame(NEHER2016_H3_SITE_ROWS).drop_duplicates(subset=["site"]).rename(
        columns={"paper_category": "neher2016_category", "paper_note": "neher2016_note"}
    )
    neher_df["named_in_neher2016"] = True
    harvey_df = pd.DataFrame(WIC2023_H3_SITE_ROWS).drop_duplicates(subset=["site"]).rename(
        columns={"paper_category": "wic2023_category", "paper_note": "wic2023_note"}
    )
    harvey_df["named_in_wic2023"] = True
    shah_df = pd.DataFrame(SHAH2024_H3_SITE_ROWS).drop_duplicates(subset=["site"]).rename(
        columns={"paper_category": "shah2024_category", "paper_note": "shah2024_note"}
    )
    shah_df["named_in_shah2024"] = True

    merged = (
        df.merge(neher_df, on="site", how="left")
        .merge(harvey_df, on="site", how="left")
        .merge(shah_df, on="site", how="left")
        .fillna({"named_in_neher2016": False, "named_in_wic2023": False, "named_in_shah2024": False})
    )
    merged["named_in_any_reference"] = (
        merged["named_in_neher2016"] | merged["named_in_wic2023"] | merged["named_in_shah2024"]
    )
    merged["paper_named"] = merged["named_in_neher2016"]
    merged["paper_category"] = merged["neher2016_category"]
    merged["paper_note"] = merged["neher2016_note"]
    return merged


@dataclass
class FoldOutputs:
    shap_blocks: list[pd.DataFrame]
    feature_blocks: list[pd.DataFrame]
    best_iterations: list[int]
    sub_feature_abs_sum: pd.Series
    sub_feature_signed_sum: pd.Series
    sub_fold_feature_abs_rows: list[dict[str, float | int]]
    sub_best_iterations: list[int]
    total_sub_rows: int
    sub_reuse_stats: object
    shuf_shap_blocks: list[pd.DataFrame]
    shuf_best_iterations: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h3n2.json")
    parser.add_argument("--n-splits", type=int, default=None)
    return parser.parse_args()


def top_terms(series: pd.Series, n: int = 3) -> str:
    ranked = series.sort_values(ascending=False)
    ranked = ranked[ranked > 0]
    return ", ".join(ranked.head(n).index.tolist())


def parse_substitution_site(feature: str) -> int | None:
    match = re.fullmatch(r"sub_(\d+)_([A-Z])_([A-Z])", feature)
    if match is None:
        return None
    return int(match.group(1))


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


def prepare_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category")
    return X


def fit_additive_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "_split_standardized_titer",
    include_virus_offset: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    virus_col = "virus_strain_matched" if include_virus_offset else None
    additive = fit_additive_effects(
        df=train_df,
        target_col=target_col,
        virus_col=virus_col,
        serum_col="serumIsolate",
    )
    train_base = apply_additive_effects(
        train_df,
        serum_col="serumIsolate",
        virus_col=virus_col,
        intercept=float(additive["intercept"]),
        serum_effects=additive["serum_effects"],
        virus_effects=additive["virus_effects"],
    )
    test_base = apply_additive_effects(
        test_df,
        serum_col="serumIsolate",
        virus_col=virus_col,
        intercept=float(additive["intercept"]),
        serum_effects=additive["serum_effects"],
        virus_effects=additive["virus_effects"],
    )
    return train_base, test_base


def fit_shap_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    selection: tuple,
    params: dict,
) -> tuple[lgb.LGBMRegressor, pd.DataFrame]:
    categorical_cols = [c for c in X_train.columns if str(X_train[c].dtype) == "category"]
    model = fit_selected_model(X_train, y_train, params, selection, categorical_cols)
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_df = pd.DataFrame(shap_values, columns=X_test.columns)
    return model, shap_df


def build_feature_block(
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    fold: int,
    test_idx: np.ndarray,
    distance_cols: list[str],
) -> pd.DataFrame:
    meta_cols = [
        c
        for c in [
            "virus_strain_matched",
            "serum_strain_matched",
            "serumIsolate",
            "virus_ha1_sequence",
            "serum_ha1_sequence",
        ]
        if c in test_df.columns
    ] + [col for col in distance_cols if col in test_df.columns]
    feature_block = test_df[meta_cols].reset_index(drop=True)
    # Avoid duplicate distance columns already present in X_test
    keep_x = [c for c in X_test.columns if c not in feature_block.columns]
    feature_block = pd.concat([feature_block, X_test[keep_x].reset_index(drop=True)], axis=1)
    feature_block["fold"] = fold
    feature_block["row_index"] = test_idx
    return feature_block


def run_cv_shap(
    df: pd.DataFrame,
    df_substitution: pd.DataFrame,
    main_cols: list[str],
    substitution_cols: list[str],
    params: dict,
    n_splits: int,
    distance_cols: list[str],
    group_col: str = "virus_ha1_sequence",
    log_titer_col: str = "log2_titer",
    homologous_agg: str = "max",
    homologous_fallback: str = "max_observed",
    include_virus_offset: bool = True,
    run_shuffled_outcome_control: bool = True,
    max_site: int = 328,
) -> FoldOutputs:
    rng_seed = int(params.get("random_state", 42))
    target_col = "_split_standardized_titer"
    target_builder = make_nb_target_builder(
        log_titer_col=log_titer_col, homologous_agg=homologous_agg, homologous_fallback=homologous_fallback
    )

    shap_blocks: list[pd.DataFrame] = []
    feature_blocks: list[pd.DataFrame] = []
    best_iterations: list[int] = []
    shuf_shap_blocks: list[pd.DataFrame] = []
    shuf_best_iterations: list[int] = []

    sub_feature_abs_sum = pd.Series(0.0, index=substitution_cols, dtype=float)
    sub_feature_signed_sum = pd.Series(0.0, index=substitution_cols, dtype=float)
    sub_fold_feature_abs_rows: list[dict[str, float | int]] = []
    sub_best_iterations: list[int] = []
    total_sub_rows = 0
    sub_reuse_stats = new_reuse_stats()

    folds = scorable_assay_folds(df, group_col, n_splits, target_builder)
    for fold, (train_idx, test_idx, y_train_std, y_test_std, outer_groups) in enumerate(folds, start=1):
        if not len(test_idx):
            continue
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        train_sub = df_substitution.iloc[train_idx].copy()
        test_sub = df_substitution.iloc[test_idx].copy()

        train_df[target_col] = y_train_std
        test_df[target_col] = y_test_std

        train_base, _ = fit_additive_baseline(
            train_df=train_df,
            test_df=test_df,
            target_col=target_col,
            include_virus_offset=include_virus_offset,
        )
        y_train = y_train_std - train_base
        selection = inner_selection(
            train_df,
            group_col=group_col,
            baseline_fitter=lambda a, b: fit_additive_baseline(
                a, b, target_col=target_col, include_virus_offset=include_virus_offset
            ),
            target_builder=target_builder,
            target_col=target_col,
            random_state=rng_seed,
            outer_groups=outer_groups,
        )

        X_train = prepare_frame(train_df, main_cols)
        X_test = prepare_frame(test_df, main_cols)
        model, shap_df = fit_shap_model(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            selection=selection,
            params=params,
        )
        best_iterations.append(int(model.n_estimators_))

        shap_df["fold"] = fold
        shap_df["row_index"] = test_idx
        shap_blocks.append(shap_df)
        fblock = build_feature_block(
            test_df=test_df,
            X_test=X_test,
            fold=fold,
            test_idx=test_idx,
            distance_cols=distance_cols,
        )
        feature_blocks.append(fblock)

        # Like-for-like shuffled-outcome SHAP control (Item 22)
        if run_shuffled_outcome_control:
            shuf_rng = np.random.default_rng(rng_seed + 1000 + fold)
            s_fit_idx, s_stop_idx, s_fit_y, s_stop_y = selection
            shuf_sel = (s_fit_idx, s_stop_idx, shuf_rng.permutation(s_fit_y), shuf_rng.permutation(s_stop_y))
            shuf_model, shuf_shap_df = fit_shap_model(
                X_train=X_train,
                y_train=shuf_rng.permutation(y_train),
                X_test=X_test,
                selection=shuf_sel,
                params=params,
            )
            shuf_best_iterations.append(int(shuf_model.n_estimators_))
            shuf_shap_df["fold"] = fold
            shuf_shap_blocks.append(shuf_shap_df)

        if not substitution_cols:
            continue

        X_sub_train = prepare_frame(train_sub, substitution_cols)
        X_sub_test = prepare_frame(test_sub, substitution_cols)
        sub_model, sub_shap_df = fit_shap_model(
            X_train=X_sub_train,
            y_train=y_train,
            X_test=X_sub_test,
            selection=selection,
            params=params,
        )
        sub_best_iterations.append(int(sub_model.n_estimators_))
        sub_feature_abs_sum += sub_shap_df.abs().sum(axis=0)
        sub_feature_signed_sum += sub_shap_df.sum(axis=0)
        total_sub_rows += len(sub_shap_df)
        collect_substitution_reuse_stats(
            stats=sub_reuse_stats,
            feature_values=X_sub_test.reset_index(drop=True),
            shap_values=sub_shap_df.reset_index(drop=True),
            feature_cols=substitution_cols,
            max_site=max_site,
            meta_df=fblock,
            test_ha1_col="virus_ha1_sequence",
            ref_context_col="serumIsolate",
            ref_ha1_col="serum_ha1_sequence",
            fold_col="fold",
        )

        fold_abs_mean = sub_shap_df.abs().mean(axis=0)
        sub_fold_feature_abs_rows.extend(
            {"fold": fold, "feature": feature, "fold_mean_abs_shap": float(value)}
            for feature, value in fold_abs_mean.items()
        )

    return FoldOutputs(
        shap_blocks=shap_blocks,
        feature_blocks=feature_blocks,
        best_iterations=best_iterations,
        sub_feature_abs_sum=sub_feature_abs_sum,
        sub_feature_signed_sum=sub_feature_signed_sum,
        sub_fold_feature_abs_rows=sub_fold_feature_abs_rows,
        sub_best_iterations=sub_best_iterations,
        total_sub_rows=total_sub_rows,
        sub_reuse_stats=sub_reuse_stats,
        shuf_shap_blocks=shuf_shap_blocks,
        shuf_best_iterations=shuf_best_iterations,
    )


def build_feature_summary(shap_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_abs_shap": shap_df[feature_cols].abs().mean(axis=0).to_numpy(dtype=float),
            "mean_signed_shap": shap_df[feature_cols].mean(axis=0).to_numpy(dtype=float),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    summary["rank"] = np.arange(1, len(summary) + 1)
    return summary


def build_site_state_outputs(
    shap_df: pd.DataFrame,
    change_cols: list[str],
    virus_aa_cols: list[str],
    serum_aa_cols: list[str],
    paper_sites: pd.DataFrame,
    koel_sites: set[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    site_rows = []
    fold_site_rows = []
    for site in range(1, len(change_cols) + 1):
        change_col = f"change_{site}"
        virus_cols = [c for c in virus_aa_cols if c[1:] == str(site)]
        serum_cols = [c for c in serum_aa_cols if c[:-1] == str(site)]
        available = [change_col] + virus_cols + serum_cols
        block = shap_df[available]
        site_rows.append(
            {
                "feature": f"site_{site}",
                "site": site,
                "mean_abs_shap": float(block.abs().sum(axis=1).mean()),
                "mean_abs_net_site_shap": float(block.sum(axis=1).abs().mean()),
                "mean_abs_shap_change": float(shap_df[[change_col]].abs().sum(axis=1).mean()),
                "mean_abs_shap_virus_aa": float(shap_df[virus_cols].abs().sum(axis=1).mean()) if virus_cols else 0.0,
                "mean_abs_shap_serum_aa": float(shap_df[serum_cols].abs().sum(axis=1).mean()) if serum_cols else 0.0,
                "mean_signed_shap_change": float(shap_df[[change_col]].sum(axis=1).mean()),
                "mean_signed_shap_virus_aa": float(shap_df[virus_cols].sum(axis=1).mean()) if virus_cols else 0.0,
                "mean_signed_shap_serum_aa": float(shap_df[serum_cols].sum(axis=1).mean()) if serum_cols else 0.0,
                "top_virus_aa_terms": top_terms(shap_df[virus_cols].abs().mean(axis=0), n=3) if virus_cols else "",
                "top_serum_aa_terms": top_terms(shap_df[serum_cols].abs().mean(axis=0), n=3) if serum_cols else "",
            }
        )
        for fold in sorted(shap_df["fold"].unique()):
            fold_df = shap_df.loc[shap_df["fold"] == fold, available]
            fold_site_rows.append(
                {
                    "fold": int(fold),
                    "site": site,
                    "fold_mean_abs_shap": float(fold_df.abs().sum(axis=1).mean()),
                }
            )

    site_importance = (
        pd.DataFrame(site_rows)
        .sort_values(["mean_abs_shap", "site"], ascending=[False, True])
        .reset_index(drop=True)
    )
    site_importance["rank"] = np.arange(1, len(site_importance) + 1)
    site_importance["average_rank"] = site_importance["mean_abs_shap"].rank(method="average", ascending=False)
    site_importance["net_site_rank"] = site_importance["mean_abs_net_site_shap"].rank(
        method="average", ascending=False
    )
    site_importance["is_zero_shap"] = site_importance["mean_abs_shap"] <= 0.0
    site_importance["is_koel_site"] = site_importance["site"].isin(koel_sites)
    site_importance["in_top_30"] = site_importance["rank"] <= 30
    site_importance = add_reference_membership(site_importance.merge(paper_sites, on="site", how="left"))

    fold_site_df = pd.DataFrame(fold_site_rows).sort_values(
        ["fold", "fold_mean_abs_shap", "site"],
        ascending=[True, False, True],
    )
    fold_site_df["fold_rank"] = fold_site_df.groupby("fold")["fold_mean_abs_shap"].rank(
        method="average",
        ascending=False,
    )
    site_stability = build_site_stability(
        fold_site_df=fold_site_df,
        site_importance=site_importance,
        merge_cols=[
            "site",
            "rank",
            "average_rank",
            "mean_abs_shap",
            "mean_abs_net_site_shap",
            "net_site_rank",
            "paper_named",
            "paper_category",
            "paper_note",
            "named_in_neher2016",
            "named_in_wic2023",
            "named_in_shah2024",
            "named_in_any_reference",
            "is_koel_site",
            "in_top_30",
        ],
    )
    return site_importance, site_stability


def build_site_stability(
    fold_site_df: pd.DataFrame,
    site_importance: pd.DataFrame,
    merge_cols: list[str],
) -> pd.DataFrame:
    stability_df = (
        fold_site_df.groupby("site")
        .agg(
            mean_rank=("fold_rank", "mean"),
            sd_rank=("fold_rank", "std"),
            median_rank=("fold_rank", "median"),
            iqr_rank=("fold_rank", lambda s: float(np.percentile(s, 75) - np.percentile(s, 25))),
            min_rank=("fold_rank", "min"),
            max_rank=("fold_rank", "max"),
            mean_fold_abs_shap=("fold_mean_abs_shap", "mean"),
            sd_fold_abs_shap=("fold_mean_abs_shap", "std"),
            top10_frequency=("fold_rank", lambda s: float(np.mean(np.asarray(s) <= 10))),
            top20_frequency=("fold_rank", lambda s: float(np.mean(np.asarray(s) <= 20))),
            top30_frequency=("fold_rank", lambda s: float(np.mean(np.asarray(s) <= 30))),
        )
        .reset_index()
    )
    stability_df["sd_rank"] = stability_df["sd_rank"].fillna(0.0)
    stability_df["sd_fold_abs_shap"] = stability_df["sd_fold_abs_shap"].fillna(0.0)
    return stability_df.merge(site_importance[merge_cols], on="site", how="left").sort_values("rank")


def build_substitution_outputs(
    feature_summary: pd.DataFrame,
    fold_feature_abs_rows: list[dict[str, float | int]],
    all_sites: list[int],
    paper_sites: pd.DataFrame,
    koel_sites: set[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub_feature_summary = feature_summary[feature_summary["feature"].str.startswith("sub_")].copy()
    sub_feature_summary["site"] = sub_feature_summary["feature"].map(parse_substitution_site)
    sub_feature_summary = sub_feature_summary.dropna(subset=["site"]).copy()
    sub_feature_summary["site"] = sub_feature_summary["site"].astype(int)

    feature_abs_mean = (
        sub_feature_summary.set_index("feature")["mean_abs_shap"] if not sub_feature_summary.empty else pd.Series(dtype=float)
    )
    site_rows = []
    for site in all_sites:
        site_features = sub_feature_summary.loc[sub_feature_summary["site"] == site].copy()
        site_rows.append(
            {
                "feature": f"site_{site}",
                "site": site,
                "mean_abs_shap": float(site_features["mean_abs_shap"].sum()) if not site_features.empty else 0.0,
                "mean_signed_shap": float(site_features["mean_signed_shap"].sum()) if not site_features.empty else 0.0,
                "n_substitution_features": int(len(site_features)),
                "top_substitution_terms": (
                    top_terms(feature_abs_mean.loc[site_features["feature"]], n=3) if not site_features.empty else ""
                ),
            }
        )

    site_importance = (
        pd.DataFrame(site_rows)
        .sort_values(["mean_abs_shap", "site"], ascending=[False, True])
        .reset_index(drop=True)
    )
    site_importance["rank"] = np.arange(1, len(site_importance) + 1)
    site_importance["average_rank"] = site_importance["mean_abs_shap"].rank(method="average", ascending=False)
    site_importance["is_koel_site"] = site_importance["site"].isin(koel_sites)
    site_importance["in_top_30"] = site_importance["rank"] <= 30
    site_importance = add_reference_membership(site_importance.merge(paper_sites, on="site", how="left"))

    fold_feature_abs_df = pd.DataFrame(fold_feature_abs_rows)
    if not fold_feature_abs_df.empty:
        fold_feature_abs_df = fold_feature_abs_df[fold_feature_abs_df["feature"].str.startswith("sub_")].copy()
        fold_feature_abs_df["site"] = fold_feature_abs_df["feature"].map(parse_substitution_site)
        fold_feature_abs_df = fold_feature_abs_df.dropna(subset=["site"]).copy()
        fold_feature_abs_df["site"] = fold_feature_abs_df["site"].astype(int)
        fold_site_df = fold_feature_abs_df.groupby(["fold", "site"], as_index=False)["fold_mean_abs_shap"].sum()
        folds = sorted(fold_site_df["fold"].unique())
        full_index = pd.MultiIndex.from_product([folds, all_sites], names=["fold", "site"])
        fold_site_df = fold_site_df.set_index(["fold", "site"]).reindex(full_index, fill_value=0.0).reset_index()
        fold_site_df = fold_site_df.sort_values(["fold", "fold_mean_abs_shap", "site"], ascending=[True, False, True])
        fold_site_df["fold_rank"] = fold_site_df.groupby("fold")["fold_mean_abs_shap"].rank(
            method="average",
            ascending=False,
        )
    else:
        fold_site_df = pd.DataFrame(columns=["fold", "site", "fold_mean_abs_shap", "fold_rank"])

    site_stability = build_site_stability(
        fold_site_df=fold_site_df,
        site_importance=site_importance,
        merge_cols=[
            "site",
            "rank",
            "average_rank",
            "mean_abs_shap",
            "mean_signed_shap",
            "n_substitution_features",
            "top_substitution_terms",
            "paper_named",
            "paper_category",
            "paper_note",
            "named_in_neher2016",
            "named_in_wic2023",
            "named_in_shah2024",
            "named_in_any_reference",
            "is_koel_site",
            "in_top_30",
        ],
    )
    return site_importance, site_stability


def build_validation_summary(
    site_importance: pd.DataFrame,
    koel_sites: set[int],
    mean_best_iteration: float | None,
    best_iterations: list[int],
) -> dict[str, object]:
    koel_ranks = site_importance.loc[site_importance["is_koel_site"], "average_rank"].to_numpy(dtype=float)
    top30_primary = set(site_importance.loc[site_importance["rank"] <= 30, "site"].astype(int))
    top30_net = set(site_importance.nsmallest(30, "net_site_rank")["site"].astype(int)) if "net_site_rank" in site_importance.columns else set()
    net_rho = (
        float(spearmanr(site_importance["mean_abs_shap"], site_importance["mean_abs_net_site_shap"]).correlation)
        if "mean_abs_net_site_shap" in site_importance.columns
        else None
    )
    return {
        "shap_version": str(shap.__version__),
        "explainer": "shap.TreeExplainer",
        "feature_perturbation": "tree_path_dependent",
        "model_output": "raw",
        "background_definition": "training_tree_path_dependent_no_external_background",
        "n_sites_evaluated": int(len(site_importance)),
        "n_zero_shap_sites": int((site_importance["mean_abs_shap"] <= 0.0).sum()),
        "koel_sites": sorted(koel_sites),
        "koel_top30_overlap": int(len(top30_primary & koel_sites)),
        "koel_median_rank": float(np.median(koel_ranks)) if len(koel_ranks) else None,
        "component_vs_net_top30_overlap": int(len(top30_primary & top30_net)) if top30_net else None,
        "component_vs_net_spearman": net_rho,
        "mean_best_iteration": mean_best_iteration,
        "best_iterations_per_fold": [int(x) for x in best_iterations],
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(cfg["output_dir"])
    subtype = cfg["subtype"]
    df = pd.read_csv(out_dir / f"{subtype}_feature_matrix.csv", low_memory=False)
    df_substitution = pd.read_csv(out_dir / f"{subtype}_substitution_feature_matrix.csv", low_memory=False)

    group_col = str(cfg.get("cv_group_col", "virus_ha1_sequence"))
    change_cols, virus_aa_cols, serum_aa_cols = get_site_state_columns(df)
    max_site = len(change_cols)
    distance_cols = get_distance_feature_cols(cfg)
    main_cols = change_cols + virus_aa_cols + serum_aa_cols + distance_cols
    substitution_cols = sorted([c for c in df_substitution.columns if c.startswith("sub_")]) + distance_cols

    n_splits = min(args.n_splits or int(cfg.get("n_splits", 5)), int(df[group_col].nunique()))
    params = get_lightgbm_params(int(cfg.get("random_state", 42)))
    fold_outputs = run_cv_shap(
        df=df,
        df_substitution=df_substitution,
        main_cols=main_cols,
        substitution_cols=substitution_cols,
        params=params,
        n_splits=n_splits,
        distance_cols=distance_cols,
        group_col=group_col,
        log_titer_col="log2_titer",
        homologous_agg=str(cfg.get("homologous_agg", "max")),
        homologous_fallback=str(cfg.get("homologous_fallback", "max_observed")),
        include_virus_offset=True,
        run_shuffled_outcome_control=True,
        max_site=max_site,
    )

    shap_df = pd.concat(fold_outputs.shap_blocks, ignore_index=True)
    shap_feature_df = pd.concat(fold_outputs.feature_blocks, ignore_index=True)
    feature_summary = build_feature_summary(shap_df=shap_df, feature_cols=main_cols)

    paper_sites = pd.DataFrame(PAPER_SITE_ROWS).drop_duplicates(subset=["site"])
    koel_sites = set(int(x) for x in cfg.get("koel_sites", [145, 155, 156, 158, 159, 189, 193]))
    site_importance, site_stability = build_site_state_outputs(
        shap_df=shap_df,
        change_cols=change_cols,
        virus_aa_cols=virus_aa_cols,
        serum_aa_cols=serum_aa_cols,
        paper_sites=paper_sites,
        koel_sites=koel_sites,
    )

    # Shuffled-outcome site summary + outcome-free controls (Items 22-23)
    controls_df = compute_outcome_free_site_controls(
        df=df,
        change_cols=change_cols,
        virus_ha1_col="virus_ha1_sequence",
        serum_ha1_col="serum_ha1_sequence",
    )
    if fold_outputs.shuf_shap_blocks:
        shuf_shap_df = pd.concat(fold_outputs.shuf_shap_blocks, ignore_index=True)
        shuf_site_imp, _ = build_site_state_outputs(
            shap_df=shuf_shap_df,
            change_cols=change_cols,
            virus_aa_cols=virus_aa_cols,
            serum_aa_cols=serum_aa_cols,
            paper_sites=paper_sites,
            koel_sites=koel_sites,
        )
        shuf_site_imp.to_csv(out_dir / f"{subtype}_shuffled_outcome_site_summary.tsv", sep="\t", index=False)
        controls_df = controls_df.merge(
            shuf_site_imp[["site", "mean_abs_shap", "rank", "average_rank"]].rename(
                columns={
                    "mean_abs_shap": "shuffled_outcome_mean_abs_shap",
                    "rank": "shuffled_outcome_rank",
                    "average_rank": "shuffled_outcome_average_rank",
                }
            ),
            on="site",
            how="left",
        )
    controls_path = out_dir / f"{subtype}_outcome_free_site_controls.tsv"
    controls_df.to_csv(controls_path, sep="\t", index=False)

    # Collinearity diagnostic across top-30 sites (Item 29)
    top30_sites = site_importance.nsmallest(30, "rank")["site"].astype(int).tolist()
    collin_summary, collin_pairs = compute_top30_collinearity_diagnostic(df=df, top_sites=top30_sites)
    (out_dir / f"{subtype}_top30_collinearity.json").write_text(json.dumps(collin_summary, indent=2), encoding="utf-8")
    collin_pairs.to_csv(out_dir / f"{subtype}_top30_collinearity_pairs.tsv", sep="\t", index=False)

    substitution_feature_summary = None
    substitution_site_importance = None
    substitution_site_stability = None
    substitution_validation = None
    if substitution_cols and fold_outputs.total_sub_rows > 0:
        substitution_feature_summary = pd.DataFrame(
            {
                "feature": substitution_cols,
                "mean_abs_shap": (fold_outputs.sub_feature_abs_sum / fold_outputs.total_sub_rows).to_numpy(dtype=float),
                "mean_signed_shap": (fold_outputs.sub_feature_signed_sum / fold_outputs.total_sub_rows).to_numpy(dtype=float),
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        substitution_feature_summary["rank"] = np.arange(1, len(substitution_feature_summary) + 1)
        substitution_site_importance, substitution_site_stability = build_substitution_outputs(
            feature_summary=substitution_feature_summary,
            fold_feature_abs_rows=fold_outputs.sub_fold_feature_abs_rows,
            all_sites=list(range(1, max_site + 1)),
            paper_sites=paper_sites,
            koel_sites=koel_sites,
        )
        substitution_validation = build_validation_summary(
            site_importance=substitution_site_importance,
            koel_sites=koel_sites,
            mean_best_iteration=float(np.mean(fold_outputs.sub_best_iterations)) if fold_outputs.sub_best_iterations else None,
            best_iterations=fold_outputs.sub_best_iterations,
        )

    validation = build_validation_summary(
        site_importance=site_importance,
        koel_sites=koel_sites,
        mean_best_iteration=float(np.mean(fold_outputs.best_iterations)) if fold_outputs.best_iterations else None,
        best_iterations=fold_outputs.best_iterations,
    )
    validation["cv_group_col"] = group_col
    validation["n_test_rows_for_shap"] = int(len(shap_feature_df))
    validation["n_shap_folds"] = int(n_splits)
    validation["n_polymorphic_sites"] = int(controls_df["is_polymorphic"].sum())
    validation["n_maf_ge_1pct_sites"] = int(controls_df["is_maf_ge_1pct"].sum())
    validation["top30_collinearity"] = collin_summary
    if substitution_validation is not None:
        validation["substitution_model"] = {
            **substitution_validation,
            "n_test_rows_for_shap": int(fold_outputs.total_sub_rows),
            "n_shap_folds": int(n_splits),
        }

    # Save all primary & diagnostic outputs
    shap_df.to_csv(out_dir / f"{subtype}_shap_values.csv", index=False)
    shap_feature_df.to_csv(out_dir / f"{subtype}_shap_test_features.csv", index=False)
    feature_summary.to_csv(out_dir / f"{subtype}_feature_shap_importance.csv", index=False)
    site_importance.to_csv(out_dir / f"{subtype}_site_importance.csv", index=False)
    site_summary_cols = [
        "site",
        "rank",
        "average_rank",
        "mean_abs_shap",
        "mean_abs_net_site_shap",
        "net_site_rank",
        "mean_abs_shap_change",
        "mean_abs_shap_virus_aa",
        "mean_abs_shap_serum_aa",
        "mean_signed_shap_change",
        "mean_signed_shap_virus_aa",
        "mean_signed_shap_serum_aa",
        "top_virus_aa_terms",
        "top_serum_aa_terms",
        "paper_named",
        "paper_category",
        "paper_note",
        "named_in_neher2016",
        "neher2016_category",
        "neher2016_note",
        "named_in_wic2023",
        "wic2023_category",
        "wic2023_note",
        "named_in_shah2024",
        "shah2024_category",
        "shah2024_note",
        "named_in_any_reference",
        "is_koel_site",
        "in_top_30",
    ]
    site_importance[site_summary_cols].to_csv(out_dir / f"{subtype}_site_summary.tsv", sep="\t", index=False)
    site_stability.to_csv(out_dir / f"{subtype}_site_stability.tsv", sep="\t", index=False)

    if substitution_feature_summary is not None and substitution_site_importance is not None and substitution_site_stability is not None:
        substitution_feature_summary.to_csv(out_dir / f"{subtype}_substitution_feature_shap_importance.csv", index=False)
        substitution_site_importance.to_csv(out_dir / f"{subtype}_substitution_site_importance.csv", index=False)
        sub_summary_cols = [
            "site",
            "rank",
            "average_rank",
            "mean_abs_shap",
            "mean_signed_shap",
            "n_substitution_features",
            "top_substitution_terms",
            "paper_named",
            "paper_category",
            "paper_note",
            "named_in_neher2016",
            "neher2016_category",
            "neher2016_note",
            "named_in_wic2023",
            "wic2023_category",
            "wic2023_note",
            "named_in_shah2024",
            "shah2024_category",
            "shah2024_note",
            "named_in_any_reference",
            "is_koel_site",
            "in_top_30",
        ]
        substitution_site_importance[sub_summary_cols].to_csv(
            out_dir / f"{subtype}_substitution_site_summary.tsv", sep="\t", index=False
        )
        substitution_site_stability.to_csv(out_dir / f"{subtype}_substitution_site_stability.tsv", sep="\t", index=False)

    # Reusable SHAP table with Item 28 independent-context support columns
    reuse_stats = new_reuse_stats()
    collect_site_state_reuse_stats(
        stats=reuse_stats,
        feature_values=shap_feature_df,
        shap_values=shap_df,
        feature_cols=feature_summary["feature"].astype(str).tolist(),
        max_site=max_site,
        meta_df=shap_feature_df,
        test_ha1_col="virus_ha1_sequence",
        ref_context_col="serumIsolate",
        ref_ha1_col="serum_ha1_sequence",
        fold_col="fold",
    )
    merge_reuse_stats(reuse_stats, fold_outputs.sub_reuse_stats)
    reuse_stats_to_table(reuse_stats).to_csv(out_dir / f"{subtype}_reusable_shap_values.tsv", sep="\t", index=False)

    (out_dir / f"{subtype}_koel_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    lines = [
        f"SHAP version={shap.__version__}, TreeExplainer(feature_perturbation='tree_path_dependent', model_output='raw')",
        f"CV group column: {group_col}; rows explained: {len(shap_feature_df)}; sites: 1-{max_site}",
        f"Polymorphic HA1 sites: {validation['n_polymorphic_sites']}/{max_site}; MAF>=1%: {validation['n_maf_ge_1pct_sites']}; zero-SHAP sites: {validation['n_zero_shap_sites']}",
        f"Primary vs net within-row site magnitude: top-30 overlap={validation['component_vs_net_top30_overlap']}/30, Spearman={validation['component_vs_net_spearman']:.4f}",
        f"Top-30 collinearity: max |phi|={collin_summary['max_abs_phi']:.3f}, median={collin_summary['median_abs_phi']:.3f}, pairs>=0.7={collin_summary['n_pairs_ge_0.7']}, exact_dups={collin_summary['n_exact_duplicate_pairs']}",
        f"Saved outcome-free site controls: {controls_path}",
    ]
    append_qc_log(cfg, "07_shap_analysis", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
