#!/usr/bin/env python3
"""Compute cross-validated SHAP summaries, context support, outcome-free controls, and collinearity diagnostics for WIC."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from common import (
    append_qc_log,
    apply_additive_effects_multi,
    fit_additive_effects_multi,
    get_distance_feature_cols,
    get_lightgbm_params,
    load_config,
    make_wic_target_builder,
)
from model_validation import fit_selected_model, inner_selection, scorable_assay_folds
from modeling_metrics import compute_outcome_free_site_controls, compute_top30_collinearity_diagnostic
from paper_sites import NEHER2016_H3_SITE_ROWS, SHAH2024_H3_SITE_ROWS, WIC2023_H3_SITE_ROWS
from shap_reuse import (
    collect_site_state_reuse_stats,
    collect_substitution_reuse_stats,
    new_reuse_stats,
    reuse_stats_to_table,
)

ADDITIVE_FACTOR_COLS = [
    "serumSequenceId",
    "assay_date_label",
    "virus_passage_class",
    "reference_passage_class",
    "antiserum_class",
    "rbc_type",
]

CONTEXT_COLS = [
    "temporal_distance",
    "virus_passage_class",
    "reference_passage_class",
    "virus_passage_known",
    "reference_passage_known",
    "antiserum_class",
    "rbc_type",
    "rbc_species",
    "oseltamivir_present",
    "oseltamivir_nm",
]


def get_context_cols(cfg: dict, df: pd.DataFrame | None = None) -> tuple[list[str], list[str]]:
    context_cols = CONTEXT_COLS.copy()
    for col in get_distance_feature_cols(cfg):
        if col not in context_cols:
            context_cols.append(col)
    if df is None:
        return context_cols, []
    active = []
    dropped = []
    for col in context_cols:
        if col not in df.columns:
            continue
        if df[col].dropna().nunique() < 2:
            dropped.append(col)
        else:
            active.append(col)
    return active, dropped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="H3N2-WIC/config/wic_ha1_model.json")
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--max-rows-per-fold", type=int, default=2500)
    return parser.parse_args()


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
) -> tuple[np.ndarray, np.ndarray]:
    additive = fit_additive_effects_multi(
        df=train_df,
        target_col=target_col,
        factor_cols=ADDITIVE_FACTOR_COLS,
    )
    active_cols = list(additive["factor_cols"])
    train_base = apply_additive_effects_multi(
        train_df,
        factor_cols=active_cols,
        intercept=float(additive["intercept"]),
        factor_effects=additive["factor_effects"],
    )
    val_base = apply_additive_effects_multi(
        val_df,
        factor_cols=active_cols,
        intercept=float(additive["intercept"]),
        factor_effects=additive["factor_effects"],
    )
    return train_base, val_base


def top_terms_from_feature_means(feature_means: pd.Series, cols: list[str], n: int = 3) -> str:
    if not cols:
        return ""
    ranked = feature_means.loc[cols].sort_values(ascending=False)
    ranked = ranked[ranked > 0]
    return ", ".join(ranked.head(n).index.tolist())


def parse_substitution_site(feature: str) -> int | None:
    match = re.fullmatch(r"sub_(\d+)_([A-Z])_([A-Z])", feature)
    if match is None:
        return None
    return int(match.group(1))


def summarize_reference_ranks(site_importance: pd.DataFrame, site_set: set[int]) -> dict[str, float | int | None]:
    ref_ranks = site_importance.loc[site_importance["site"].isin(site_set), "average_rank"].to_numpy(dtype=float)
    top10 = set(site_importance.loc[site_importance["rank"] <= 10, "site"].astype(int))
    top20 = set(site_importance.loc[site_importance["rank"] <= 20, "site"].astype(int))
    top30 = set(site_importance.loc[site_importance["rank"] <= 30, "site"].astype(int))
    return {
        "n_reference_sites": int(len(site_set)),
        "median_rank": float(np.median(ref_ranks)) if len(ref_ranks) else None,
        "mean_rank": float(np.mean(ref_ranks)) if len(ref_ranks) else None,
        "top10_overlap": int(len(top10 & site_set)),
        "top20_overlap": int(len(top20 & site_set)),
        "top30_overlap": int(len(top30 & site_set)),
    }


def build_site_summary_from_accumulators(
    feature_abs_mean: pd.Series,
    feature_signed_mean: pd.Series,
    net_site_abs_sum: dict[int, float],
    total_rows: int,
    change_cols: list[str],
    virus_aa_cols: list[str],
    serum_aa_cols: list[str],
    neher_df: pd.DataFrame,
    wic_df: pd.DataFrame,
    shah_df: pd.DataFrame,
) -> pd.DataFrame:
    site_rows = []
    for site in range(1, len(change_cols) + 1):
        change_col = f"change_{site}"
        virus_cols = [c for c in virus_aa_cols if c[1:] == str(site)]
        serum_cols = [c for c in serum_aa_cols if c[:-1] == str(site)]
        available = [change_col] + virus_cols + serum_cols
        site_rows.append(
            {
                "feature": f"site_{site}",
                "site": site,
                "mean_abs_shap": float(feature_abs_mean.loc[available].sum()),
                "mean_abs_net_site_shap": float(net_site_abs_sum[site] / total_rows),
                "mean_abs_shap_change": float(feature_abs_mean.loc[[change_col]].sum()),
                "mean_abs_shap_virus_aa": float(feature_abs_mean.loc[virus_cols].sum()) if virus_cols else 0.0,
                "mean_abs_shap_serum_aa": float(feature_abs_mean.loc[serum_cols].sum()) if serum_cols else 0.0,
                "mean_signed_shap_change": float(feature_signed_mean.loc[[change_col]].sum()),
                "mean_signed_shap_virus_aa": float(feature_signed_mean.loc[virus_cols].sum()) if virus_cols else 0.0,
                "mean_signed_shap_serum_aa": float(feature_signed_mean.loc[serum_cols].sum()) if serum_cols else 0.0,
                "top_virus_aa_terms": top_terms_from_feature_means(feature_abs_mean, virus_cols),
                "top_serum_aa_terms": top_terms_from_feature_means(feature_abs_mean, serum_cols),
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
    site_importance = (
        site_importance.merge(neher_df, on="site", how="left")
        .merge(wic_df, on="site", how="left")
        .merge(shah_df, on="site", how="left")
        .fillna({"named_in_neher2016": False, "named_in_wic2023": False, "named_in_shah2024": False})
    )
    site_importance["named_in_any_reference"] = (
        site_importance["named_in_neher2016"] | site_importance["named_in_wic2023"] | site_importance["named_in_shah2024"]
    )
    site_importance["in_top_30"] = site_importance["rank"] <= 30
    return site_importance


def build_substitution_outputs(
    feature_summary: pd.DataFrame,
    fold_feature_abs_rows: list[dict[str, float | int]],
    all_sites: list[int],
    neher_df: pd.DataFrame,
    wic_df: pd.DataFrame,
    shah_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub_feature_summary = feature_summary[feature_summary["feature"].str.startswith("sub_")].copy()
    sub_feature_summary["site"] = sub_feature_summary["feature"].map(parse_substitution_site)
    sub_feature_summary = sub_feature_summary.dropna(subset=["site"]).copy()
    sub_feature_summary["site"] = sub_feature_summary["site"].astype(int)

    feature_abs_mean = sub_feature_summary.set_index("feature")["mean_abs_shap"] if not sub_feature_summary.empty else pd.Series(dtype=float)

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
                    top_terms_from_feature_means(feature_abs_mean, site_features["feature"].tolist())
                    if not site_features.empty
                    else ""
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
    site_importance = (
        site_importance.merge(neher_df, on="site", how="left")
        .merge(wic_df, on="site", how="left")
        .merge(shah_df, on="site", how="left")
        .fillna({"named_in_neher2016": False, "named_in_wic2023": False, "named_in_shah2024": False})
    )
    site_importance["named_in_any_reference"] = (
        site_importance["named_in_neher2016"] | site_importance["named_in_wic2023"] | site_importance["named_in_shah2024"]
    )
    site_importance["in_top_30"] = site_importance["rank"] <= 30

    fold_feature_abs_df = pd.DataFrame(fold_feature_abs_rows)
    folds = sorted(set(int(row["fold"]) for row in fold_feature_abs_rows))
    if fold_feature_abs_df.empty:
        fold_site_df = pd.DataFrame(columns=["fold", "site", "fold_mean_abs_shap"])
    else:
        fold_feature_abs_df = fold_feature_abs_df[fold_feature_abs_df["feature"].str.startswith("sub_")].copy()
        fold_feature_abs_df["site"] = fold_feature_abs_df["feature"].map(parse_substitution_site)
        fold_feature_abs_df = fold_feature_abs_df.dropna(subset=["site"]).copy()
        fold_feature_abs_df["site"] = fold_feature_abs_df["site"].astype(int)
        fold_site_df = fold_feature_abs_df.groupby(["fold", "site"], as_index=False)["fold_mean_abs_shap"].sum()

    if folds:
        full_index = pd.MultiIndex.from_product([folds, all_sites], names=["fold", "site"])
        fold_site_df = fold_site_df.set_index(["fold", "site"]).reindex(full_index, fill_value=0.0).reset_index()
        fold_site_df = fold_site_df.sort_values(["fold", "fold_mean_abs_shap", "site"], ascending=[True, False, True])
        fold_site_df["fold_rank"] = fold_site_df.groupby("fold")["fold_mean_abs_shap"].rank(
            method="average",
            ascending=False,
        )
    else:
        fold_site_df["fold_rank"] = []

    site_stability = (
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
    site_stability["sd_rank"] = site_stability["sd_rank"].fillna(0.0)
    site_stability["sd_fold_abs_shap"] = site_stability["sd_fold_abs_shap"].fillna(0.0)
    site_stability = site_stability.merge(
        site_importance[
            [
                "site",
                "rank",
                "average_rank",
                "mean_abs_shap",
                "mean_signed_shap",
                "n_substitution_features",
                "top_substitution_terms",
                "named_in_neher2016",
                "named_in_wic2023",
                "named_in_shah2024",
                "named_in_any_reference",
                "neher2016_category",
                "neher2016_note",
                "wic2023_category",
                "wic2023_note",
                "shah2024_category",
                "shah2024_note",
                "in_top_30",
            ]
        ],
        on="site",
        how="left",
    ).sort_values("rank")

    return site_importance, site_stability


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(cfg["output_dir"])
    subtype = cfg["subtype"]
    df = pd.read_csv(out_dir / f"{subtype}_feature_matrix.tsv", sep="\t", low_memory=False)
    df_substitution = pd.read_csv(out_dir / f"{subtype}_substitution_feature_matrix.tsv", sep="\t", low_memory=False)

    group_col = str(cfg.get("cv_group_col", "virus_ha1_sequence"))
    change_cols, virus_aa_cols, serum_aa_cols = get_site_state_columns(df)
    max_site = len(change_cols)
    context_cols, dropped_const_context = get_context_cols(cfg, df)
    site_state_cols = context_cols + change_cols + virus_aa_cols + serum_aa_cols
    sub_cols = sorted([c for c in df_substitution.columns if c.startswith("sub_")])
    substitution_cols = context_cols + sub_cols

    groups = df[group_col].astype(str)
    n_splits = min(args.n_splits or int(cfg.get("n_splits", 5)), int(groups.nunique()))
    rng_seed = int(cfg.get("random_state", 42))
    params = get_lightgbm_params(rng_seed)
    homologous_agg = str(cfg.get("homologous_agg", "max"))
    homologous_fallback = str(cfg.get("homologous_fallback", "max_observed"))
    target_col = "_split_standardized_titer"

    target_builder = make_wic_target_builder(homologous_agg=homologous_agg, homologous_fallback=homologous_fallback)

    site_col_groups = {
        site: [f"change_{site}"]
        + [c for c in virus_aa_cols if c[1:] == str(site)]
        + [c for c in serum_aa_cols if c[:-1] == str(site)]
        for site in range(1, max_site + 1)
    }

    feature_abs_sum = pd.Series(0.0, index=site_state_cols, dtype=float)
    feature_signed_sum = pd.Series(0.0, index=site_state_cols, dtype=float)
    net_site_abs_sum = {site: 0.0 for site in range(1, max_site + 1)}
    fold_feature_abs_mean_rows: list[dict[str, float | int]] = []
    sample_rows = []
    total_sampled_rows = 0
    best_iterations = []

    shuf_feature_abs_sum = pd.Series(0.0, index=site_state_cols, dtype=float)
    shuf_feature_signed_sum = pd.Series(0.0, index=site_state_cols, dtype=float)
    shuf_net_site_abs_sum = {site: 0.0 for site in range(1, max_site + 1)}
    shuf_best_iterations = []

    sub_feature_abs_sum = pd.Series(0.0, index=substitution_cols, dtype=float)
    sub_feature_signed_sum = pd.Series(0.0, index=substitution_cols, dtype=float)
    sub_fold_feature_abs_mean_rows: list[dict[str, float | int]] = []
    sub_best_iterations = []
    total_sub_sampled_rows = 0
    reuse_stats = new_reuse_stats()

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

        train_base, _ = fit_split_additive(train_df=train_df, val_df=test_df, target_col=target_col)
        y_train = y_train_std - train_base
        selection = inner_selection(
            train_df,
            group_col=group_col,
            baseline_fitter=lambda a, b: fit_split_additive(a, b, target_col),
            target_builder=target_builder,
            target_col=target_col,
            random_state=rng_seed,
            outer_groups=outer_groups,
        )

        X_train = prepare_frame(train_df, site_state_cols)
        X_test = prepare_frame(test_df, site_state_cols)
        categorical_cols = [c for c in X_train.columns if str(X_train[c].dtype) == "category"]
        model = fit_selected_model(X_train, y_train, params, selection, categorical_cols)
        best_iterations.append(int(model.n_estimators_))

        if args.max_rows_per_fold and len(test_idx) > args.max_rows_per_fold:
            sample_local = np.sort(
                np.random.default_rng(rng_seed + fold).choice(
                    len(test_idx),
                    size=args.max_rows_per_fold,
                    replace=False,
                )
            )
        else:
            sample_local = np.arange(len(test_idx))

        X_shap = X_test.iloc[sample_local].copy().reset_index(drop=True)
        sampled_meta = test_df.iloc[sample_local][
            [
                c
                for c in [
                    "virusStrain",
                    "serumStrain",
                    "virusSequenceId",
                    "serumSequenceId",
                    "virus_ha1_sequence",
                    "serum_ha1_sequence",
                    "assay_year",
                ]
                if c in test_df.columns
            ]
            + [col for col in context_cols if col in test_df.columns]
        ].copy().reset_index(drop=True)
        sampled_meta["fold"] = fold
        sample_rows.append(sampled_meta)

        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
        shap_values = explainer.shap_values(X_shap)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        shap_block = pd.DataFrame(shap_values, columns=site_state_cols)
        collect_site_state_reuse_stats(
            stats=reuse_stats,
            feature_values=X_shap,
            shap_values=shap_block,
            feature_cols=site_state_cols,
            max_site=max_site,
            meta_df=sampled_meta,
            test_ha1_col="virus_ha1_sequence",
            ref_context_col="serumSequenceId",
            ref_ha1_col="serum_ha1_sequence",
            fold_col="fold",
        )

        feature_abs_sum += shap_block.abs().sum(axis=0)
        feature_signed_sum += shap_block.sum(axis=0)
        for site, cols in site_col_groups.items():
            net_site_abs_sum[site] += float(shap_block[cols].sum(axis=1).abs().sum())
        total_sampled_rows += len(shap_block)

        fold_abs_mean = shap_block.abs().mean(axis=0)
        fold_feature_abs_mean_rows.extend(
            {"fold": fold, "feature": feature, "fold_mean_abs_shap": float(value)}
            for feature, value in fold_abs_mean.items()
        )

        # Like-for-like shuffled-outcome SHAP control (Item 22)
        shuf_rng = np.random.default_rng(rng_seed + 1000 + fold)
        s_fit_idx, s_stop_idx, s_fit_y, s_stop_y = selection
        shuf_sel = (s_fit_idx, s_stop_idx, shuf_rng.permutation(s_fit_y), shuf_rng.permutation(s_stop_y))
        shuf_model = fit_selected_model(
            X_train, shuf_rng.permutation(y_train), params, shuf_sel, categorical_cols
        )
        shuf_best_iterations.append(int(shuf_model.n_estimators_))
        shuf_explainer = shap.TreeExplainer(shuf_model, feature_perturbation="tree_path_dependent", model_output="raw")
        shuf_vals = shuf_explainer.shap_values(X_shap)
        if isinstance(shuf_vals, list):
            shuf_vals = shuf_vals[0]
        shuf_block = pd.DataFrame(shuf_vals, columns=site_state_cols)
        shuf_feature_abs_sum += shuf_block.abs().sum(axis=0)
        shuf_feature_signed_sum += shuf_block.sum(axis=0)
        for site, cols in site_col_groups.items():
            shuf_net_site_abs_sum[site] += float(shuf_block[cols].sum(axis=1).abs().sum())

        if sub_cols:
            X_sub_train = prepare_frame(train_sub, substitution_cols)
            X_sub_test = prepare_frame(test_sub, substitution_cols)
            sub_cats = [c for c in X_sub_train.columns if str(X_sub_train[c].dtype) == "category"]
            model_sub = fit_selected_model(X_sub_train, y_train, params, selection, sub_cats)
            sub_best_iterations.append(int(model_sub.n_estimators_))

            X_sub_shap = X_sub_test.iloc[sample_local].copy().reset_index(drop=True)
            sub_explainer = shap.TreeExplainer(model_sub, feature_perturbation="tree_path_dependent", model_output="raw")
            sub_shap_values = sub_explainer.shap_values(X_sub_shap)
            if isinstance(sub_shap_values, list):
                sub_shap_values = sub_shap_values[0]
            sub_shap_block = pd.DataFrame(sub_shap_values, columns=substitution_cols)
            collect_substitution_reuse_stats(
                stats=reuse_stats,
                feature_values=X_sub_shap,
                shap_values=sub_shap_block,
                feature_cols=substitution_cols,
                max_site=max_site,
                meta_df=sampled_meta,
                test_ha1_col="virus_ha1_sequence",
                ref_context_col="serumSequenceId",
                ref_ha1_col="serum_ha1_sequence",
                fold_col="fold",
            )

            sub_feature_abs_sum += sub_shap_block.abs().sum(axis=0)
            sub_feature_signed_sum += sub_shap_block.sum(axis=0)
            total_sub_sampled_rows += len(sub_shap_block)

            sub_fold_abs_mean = sub_shap_block.abs().mean(axis=0)
            sub_fold_feature_abs_mean_rows.extend(
                {"fold": fold, "feature": feature, "fold_mean_abs_shap": float(value)}
                for feature, value in sub_fold_abs_mean.items()
            )

    if total_sampled_rows == 0:
        raise ValueError("No sampled SHAP rows were collected.")

    feature_summary = pd.DataFrame(
        {
            "feature": site_state_cols,
            "mean_abs_shap": (feature_abs_sum / total_sampled_rows).to_numpy(dtype=float),
            "mean_signed_shap": (feature_signed_sum / total_sampled_rows).to_numpy(dtype=float),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    feature_summary["rank"] = np.arange(1, len(feature_summary) + 1)

    neher_df = pd.DataFrame(NEHER2016_H3_SITE_ROWS).drop_duplicates(subset=["site"]).rename(
        columns={"paper_category": "neher2016_category", "paper_note": "neher2016_note"}
    )
    neher_df["named_in_neher2016"] = True
    wic_df = pd.DataFrame(WIC2023_H3_SITE_ROWS).drop_duplicates(subset=["site"]).rename(
        columns={"paper_category": "wic2023_category", "paper_note": "wic2023_note"}
    )
    wic_df["named_in_wic2023"] = True
    shah_df = pd.DataFrame(SHAH2024_H3_SITE_ROWS).drop_duplicates(subset=["site"]).rename(
        columns={"paper_category": "shah2024_category", "paper_note": "shah2024_note"}
    )
    shah_df["named_in_shah2024"] = True

    site_importance = build_site_summary_from_accumulators(
        feature_abs_mean=feature_summary.set_index("feature")["mean_abs_shap"],
        feature_signed_mean=feature_summary.set_index("feature")["mean_signed_shap"],
        net_site_abs_sum=net_site_abs_sum,
        total_rows=total_sampled_rows,
        change_cols=change_cols,
        virus_aa_cols=virus_aa_cols,
        serum_aa_cols=serum_aa_cols,
        neher_df=neher_df,
        wic_df=wic_df,
        shah_df=shah_df,
    )

    shuf_site_importance = build_site_summary_from_accumulators(
        feature_abs_mean=shuf_feature_abs_sum / total_sampled_rows,
        feature_signed_mean=shuf_feature_signed_sum / total_sampled_rows,
        net_site_abs_sum=shuf_net_site_abs_sum,
        total_rows=total_sampled_rows,
        change_cols=change_cols,
        virus_aa_cols=virus_aa_cols,
        serum_aa_cols=serum_aa_cols,
        neher_df=neher_df,
        wic_df=wic_df,
        shah_df=shah_df,
    )
    shuf_site_importance.to_csv(out_dir / f"{subtype}_shuffled_outcome_site_summary.tsv", sep="\t", index=False)

    controls_df = compute_outcome_free_site_controls(
        df=df,
        change_cols=change_cols,
        virus_ha1_col="virus_ha1_sequence",
        serum_ha1_col="serum_ha1_sequence",
    ).merge(
        shuf_site_importance[["site", "mean_abs_shap", "rank", "average_rank"]].rename(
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

    top30_sites = site_importance.nsmallest(30, "rank")["site"].astype(int).tolist()
    collin_summary, collin_pairs = compute_top30_collinearity_diagnostic(df=df, top_sites=top30_sites)
    (out_dir / f"{subtype}_top30_collinearity.json").write_text(json.dumps(collin_summary, indent=2), encoding="utf-8")
    collin_pairs.to_csv(out_dir / f"{subtype}_top30_collinearity_pairs.tsv", sep="\t", index=False)

    # Fold stability
    fold_feature_abs_df = pd.DataFrame(fold_feature_abs_mean_rows)
    fold_site_rows = []
    for fold in sorted(fold_feature_abs_df["fold"].unique()):
        fold_abs_mean = fold_feature_abs_df.loc[fold_feature_abs_df["fold"] == fold].set_index("feature")[
            "fold_mean_abs_shap"
        ]
        for site, cols in site_col_groups.items():
            fold_site_rows.append(
                {
                    "fold": int(fold),
                    "site": site,
                    "fold_mean_abs_shap": float(fold_abs_mean.loc[cols].sum()),
                }
            )
    fold_site_df = pd.DataFrame(fold_site_rows).sort_values(
        ["fold", "fold_mean_abs_shap", "site"], ascending=[True, False, True]
    )
    fold_site_df["fold_rank"] = fold_site_df.groupby("fold")["fold_mean_abs_shap"].rank(
        method="average", ascending=False
    )
    site_stability = (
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
    site_stability["sd_rank"] = site_stability["sd_rank"].fillna(0.0)
    site_stability["sd_fold_abs_shap"] = site_stability["sd_fold_abs_shap"].fillna(0.0)
    site_stability = site_stability.merge(
        site_importance[
            [
                "site",
                "rank",
                "average_rank",
                "mean_abs_shap",
                "mean_abs_net_site_shap",
                "net_site_rank",
                "named_in_neher2016",
                "named_in_wic2023",
                "named_in_shah2024",
                "named_in_any_reference",
                "neher2016_category",
                "neher2016_note",
                "wic2023_category",
                "wic2023_note",
                "shah2024_category",
                "shah2024_note",
                "in_top_30",
            ]
        ],
        on="site",
        how="left",
    ).sort_values("rank")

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
        "in_top_30",
    ]
    site_importance[site_summary_cols].to_csv(out_dir / f"{subtype}_site_summary.tsv", sep="\t", index=False)
    site_stability.to_csv(out_dir / f"{subtype}_site_stability.tsv", sep="\t", index=False)
    pd.concat(sample_rows, ignore_index=True).to_csv(out_dir / f"{subtype}_shap_sample_rows.tsv", sep="\t", index=False)

    substitution_validation = None
    if sub_cols and total_sub_sampled_rows > 0:
        sub_feature_summary = pd.DataFrame(
            {
                "feature": substitution_cols,
                "mean_abs_shap": (sub_feature_abs_sum / total_sub_sampled_rows).to_numpy(dtype=float),
                "mean_signed_shap": (sub_feature_signed_sum / total_sub_sampled_rows).to_numpy(dtype=float),
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        sub_feature_summary["rank"] = np.arange(1, len(sub_feature_summary) + 1)

        sub_site_importance, sub_site_stability = build_substitution_outputs(
            feature_summary=sub_feature_summary,
            fold_feature_abs_rows=sub_fold_feature_abs_mean_rows,
            all_sites=list(range(1, max_site + 1)),
            neher_df=neher_df,
            wic_df=wic_df,
            shah_df=shah_df,
        )
        sub_feature_summary.to_csv(out_dir / f"{subtype}_substitution_feature_shap_importance.csv", index=False)
        sub_site_importance.to_csv(out_dir / f"{subtype}_substitution_site_importance.csv", index=False)
        sub_summary_cols = [
            "site",
            "rank",
            "average_rank",
            "mean_abs_shap",
            "mean_signed_shap",
            "n_substitution_features",
            "top_substitution_terms",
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
            "in_top_30",
        ]
        sub_site_importance[sub_summary_cols].to_csv(
            out_dir / f"{subtype}_substitution_site_summary.tsv", sep="\t", index=False
        )
        sub_site_stability.to_csv(out_dir / f"{subtype}_substitution_site_stability.tsv", sep="\t", index=False)

        substitution_validation = {
            "n_shap_folds": int(n_splits),
            "max_rows_per_fold": int(args.max_rows_per_fold),
            "n_test_rows_for_shap_sample": int(total_sub_sampled_rows),
            "mean_best_iteration": float(np.mean(sub_best_iterations)) if sub_best_iterations else None,
            "best_iterations_per_fold": [int(x) for x in sub_best_iterations],
            "neher2016": summarize_reference_ranks(sub_site_importance, {int(r["site"]) for r in NEHER2016_H3_SITE_ROWS}),
            "wic2023": summarize_reference_ranks(sub_site_importance, {int(r["site"]) for r in WIC2023_H3_SITE_ROWS}),
            "shah2024": summarize_reference_ranks(sub_site_importance, {int(r["site"]) for r in SHAH2024_H3_SITE_ROWS}),
        }

    reuse_stats_to_table(reuse_stats).to_csv(out_dir / f"{subtype}_reusable_shap_values.tsv", sep="\t", index=False)

    top30_primary = set(site_importance.loc[site_importance["rank"] <= 30, "site"].astype(int))
    top30_net = set(site_importance.nsmallest(30, "net_site_rank")["site"].astype(int))
    net_rho = float(spearmanr(site_importance["mean_abs_shap"], site_importance["mean_abs_net_site_shap"]).correlation)

    validation = {
        "shap_version": str(shap.__version__),
        "explainer": "shap.TreeExplainer",
        "feature_perturbation": "tree_path_dependent",
        "model_output": "raw",
        "background_definition": "training_tree_path_dependent_no_external_background",
        "cv_group_col": group_col,
        "active_context_cols": context_cols,
        "dropped_constant_context_cols": dropped_const_context,
        "n_shap_folds": int(n_splits),
        "max_rows_per_fold": int(args.max_rows_per_fold),
        "n_test_rows_for_shap_sample": int(total_sampled_rows),
        "n_sites_evaluated": int(max_site),
        "n_zero_shap_sites": int((site_importance["mean_abs_shap"] <= 0.0).sum()),
        "n_polymorphic_sites": int(controls_df["is_polymorphic"].sum()),
        "n_maf_ge_1pct_sites": int(controls_df["is_maf_ge_1pct"].sum()),
        "component_vs_net_top30_overlap": int(len(top30_primary & top30_net)),
        "component_vs_net_spearman": net_rho,
        "top30_collinearity": collin_summary,
        "mean_best_iteration": float(np.mean(best_iterations)) if best_iterations else None,
        "best_iterations_per_fold": [int(x) for x in best_iterations],
        "neher2016": summarize_reference_ranks(site_importance, {int(r["site"]) for r in NEHER2016_H3_SITE_ROWS}),
        "wic2023": summarize_reference_ranks(site_importance, {int(r["site"]) for r in WIC2023_H3_SITE_ROWS}),
        "shah2024": summarize_reference_ranks(site_importance, {int(r["site"]) for r in SHAH2024_H3_SITE_ROWS}),
    }
    if substitution_validation is not None:
        validation["substitution_model"] = substitution_validation
    (out_dir / f"{subtype}_paper_site_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    lines = [
        f"SHAP version={shap.__version__}, TreeExplainer(feature_perturbation='tree_path_dependent', model_output='raw')",
        f"CV group column: {group_col}; sampled rows explained: {total_sampled_rows}; sites: 1-{max_site}",
        f"Polymorphic HA1 sites: {validation['n_polymorphic_sites']}/{max_site}; MAF>=1%: {validation['n_maf_ge_1pct_sites']}; zero-SHAP sites: {validation['n_zero_shap_sites']}",
        f"Primary vs net within-row site magnitude: top-30 overlap={validation['component_vs_net_top30_overlap']}/30, Spearman={net_rho:.4f}",
        f"Top-30 collinearity: max |phi|={collin_summary['max_abs_phi']:.3f}, median={collin_summary['median_abs_phi']:.3f}, pairs>=0.7={collin_summary['n_pairs_ge_0.7']}, exact_dups={collin_summary['n_exact_duplicate_pairs']}",
        f"Saved outcome-free site controls: {controls_path}",
    ]
    append_qc_log(cfg, "29_shap_analysis_wic", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
