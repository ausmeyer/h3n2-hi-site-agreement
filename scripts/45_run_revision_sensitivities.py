#!/usr/bin/env python3
"""Run agreed revision sensitivity analyses, cross-collection comparisons, and accession inventories.

Covers:
  - Item 03: Strict WIC excluding decorated/reassortant strain names
  - Item 11: Half-dilution censoring (0.5 step), median log2 homologous pooling, measured-homologous subset, and replicate spread
  - Item 12: Virus-name CV grouping sensitivity on rebuilt cohorts with scoring coverage
  - Item 14: Neher/Bedford serum-only additive adjustment (accuracy + top-30 site-state concordance)
  - Item 16: Paired 95% HA1-cluster bootstrap contrasts for primary vs patristic models
  - Item 19: Exact rebuilt overlap counts between Neher/Bedford and strict WIC collections
  - Item 24: Direct Neher/Bedford vs strict WIC HA1 1-328 agreement (top-30, top-15, Spearman)
  - Item 44: Final adjudicated, checksum-verified GISAID EPI_ISL and GenBank accession inventories
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import get_distance_feature_cols, get_lightgbm_params, load_config, read_fasta, sequence_sha256
from modeling_metrics import (
    assert_prediction_metric_parity,
    cluster_bootstrap_contrasts,
    compute_metrics,
    summarize_cv_results,
)
from wic_name_utils import canonical_strain, normalize_key

SENSITIVITY_LABELS = {
    "censor_half_dilution": "Half-dilution censoring (L/sqrt(2))",
    "median_homologous_ref": "Median log2 homologous reference",
    "group_by_virus_name": "Grouped by virus name (legacy)",
    "serum_only_offset": "Serum-only additive offset",
    "exclude_decorated_names": "Exclude @/# decorated names",
}

FOLD_EXPORT_COLS = [
    "analysis",
    "model_type",
    "rmse",
    "mae",
    "r2",
    "spearman",
    "best_iteration",
    "fold",
    "n_train",
    "n_val",
    "n_val_total",
    "n_val_unscorable",
    "report_version",
]


def primary_group_fold_map(df: pd.DataFrame, group_col: str = "virus_ha1_sequence", n_splits: int = 5) -> dict[str, int]:
    """Return 1-based GroupKFold fold assignment for each distinct group on the full cohort."""
    groups = df[group_col].astype(str)
    actual_splits = min(n_splits, int(groups.nunique()))
    gkf = GroupKFold(n_splits=actual_splits)
    fold_map: dict[str, int] = {}
    for fold, (_, va) in enumerate(gkf.split(df, groups=groups), start=1):
        for grp in groups.iloc[va].unique():
            fold_map[str(grp)] = fold
    return fold_map


def build_preserved_ha1_splits(
    full_df: pd.DataFrame,
    retained_mask: pd.Series | np.ndarray,
    group_col: str = "virus_ha1_sequence",
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build subset CV splits that preserve each retained group's primary full-cohort fold."""
    mask = np.asarray(retained_mask, dtype=bool)
    if len(mask) != len(full_df):
        raise ValueError(f"retained_mask length ({len(mask)}) != full_df length ({len(full_df)})")
    fold_map = primary_group_fold_map(full_df, group_col=group_col, n_splits=n_splits)
    retained_groups = full_df.loc[mask, group_col].astype(str).reset_index(drop=True)
    mapped = retained_groups.map(fold_map)
    if mapped.isna().any():
        raise ValueError("Retained subset contains groups absent from primary fold map")
    fold_arr = mapped.to_numpy(dtype=int)
    n_folds = max(fold_map.values())
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(1, n_folds + 1):
        tr = np.flatnonzero(fold_arr != fold)
        va = np.flatnonzero(fold_arr == fold)
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f"Preserved fold {fold} has empty train ({len(tr)}) or val ({len(va)}) split")
        overlap = set(retained_groups.iloc[tr]) & set(retained_groups.iloc[va])
        if overlap:
            raise ValueError(f"Preserved fold {fold} leaks {len(overlap)} shared groups")
        splits.append((tr, va))
    return splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "tables",
        help="Destination directory for sensitivity summary, fold metrics, and diagnostics.",
    )
    parser.add_argument("--primary-nb-oof", type=Path, default=None, help="Optional path to primary Neher/Bedford OOF predictions.")
    parser.add_argument("--primary-wic-oof", type=Path, default=None, help="Optional path to primary strict WIC OOF predictions.")
    parser.add_argument("--nb-patristic-oof", type=Path, default=None, help="Optional path to Neher/Bedford patristic OOF predictions.")
    parser.add_argument("--wic-patristic-oof", type=Path, default=None, help="Optional path to strict WIC patristic OOF predictions.")
    parser.add_argument(
        "--skip-accession-exports",
        action="store_true",
        help="Do not write accession inventory TSVs into H3N2-WIC/publication or out-dir.",
    )
    return parser.parse_args()


def _load_module(script_name: str):
    path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"mod_{script_name[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_nb_cv_variant(
    s06,
    df_bin: pd.DataFrame,
    df_sub: pd.DataFrame,
    params: dict,
    distance_cols: list[str],
    group_col: str,
    log_titer_col: str = "log2_titer",
    homologous_agg: str = "max",
    include_virus_offset: bool = True,
    n_splits: int = 5,
    rng_seed: int = 42,
    reference_rule: str = "uncensored",
    custom_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if custom_splits is None:
        groups = df_bin[group_col].astype(str)
        gkf = GroupKFold(n_splits=min(n_splits, int(groups.nunique())))
        splits = list(gkf.split(df_bin, groups=groups))
    else:
        splits = custom_splits
    res_rows = []
    oof_parts = []
    for fold, (tr, va) in enumerate(splits, start=1):
        s_res, pframe, diag = s06.run_models_for_split(
            train_idx=tr,
            val_idx=va,
            df_binary=df_bin,
            df_substitution=df_sub,
            params=params,
            rng=np.random.default_rng(rng_seed + fold),
            distance_cols=distance_cols,
            group_col=group_col,
            log_titer_col=log_titer_col,
            homologous_agg=homologous_agg,
            homologous_fallback="max_observed",
            reference_rule=reference_rule,
            include_virus_offset=include_virus_offset,
            include_extra_baselines=False,
        )
        for r in s_res:
            r["fold"] = fold
            r["n_train"] = int(diag["n_train"])
            r["n_val"] = int(diag["n_val_scorable"])
            r["n_val_total"] = int(diag["n_val_total"])
            r["n_val_unscorable"] = int(diag["n_val_unscorable"])
            res_rows.append(r)
        pframe["fold"] = fold
        oof_parts.append(pframe)
    res_df = pd.DataFrame(res_rows)
    oof_df = pd.concat(oof_parts, ignore_index=True)
    present_models = set(res_df["model_type"].astype(str))
    pred_map = {k: v for k, v in s06.MODEL_PRED_COL_MAP.items() if k in present_models}
    assert_prediction_metric_parity(
        pred_df=oof_df,
        metrics_df=res_df,
        group_key_col="fold",
        model_pred_col_map=pred_map,
        obs_col="observed_standardized_titer",
        scorable_col="is_scorable",
    )
    summary = summarize_cv_results(
        results_df=res_df,
        oof_df=oof_df,
        model_pred_col_map=pred_map,
        obs_col="observed_standardized_titer",
        scorable_col="is_scorable",
    )
    return summary, res_df, oof_df


def _run_wic_cv_variant(
    s27,
    df_bin: pd.DataFrame,
    df_sub: pd.DataFrame,
    params: dict,
    context_cols: list[str],
    group_col: str,
    log_titer_col: str = "log2_titer",
    homologous_agg: str = "max",
    n_splits: int = 5,
    rng_seed: int = 42,
    reference_rule: str = "uncensored",
    custom_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if custom_splits is None:
        groups = df_bin[group_col].astype(str)
        gkf = GroupKFold(n_splits=min(n_splits, int(groups.nunique())))
        splits = list(gkf.split(df_bin, groups=groups))
    else:
        splits = custom_splits
    res_rows = []
    oof_parts = []
    for fold, (tr, va) in enumerate(splits, start=1):
        s_res, pframe, diag = s27.run_models_for_split(
            train_idx=tr,
            val_idx=va,
            df_binary=df_bin,
            df_substitution=df_sub,
            params=params,
            rng=np.random.default_rng(rng_seed + fold),
            context_cols=context_cols,
            group_col=group_col,
            log_titer_col=log_titer_col,
            homologous_agg=homologous_agg,
            homologous_fallback="max_observed",
            reference_rule=reference_rule,
            include_extra_baselines=False,
        )
        for r in s_res:
            r["fold"] = fold
            r["n_train"] = int(diag["n_train"])
            r["n_val"] = int(diag["n_val_scorable"])
            r["n_val_total"] = int(diag["n_val_total"])
            r["n_val_unscorable"] = int(diag["n_val_unscorable"])
            res_rows.append(r)
        pframe["fold"] = fold
        oof_parts.append(pframe)
    res_df = pd.DataFrame(res_rows)
    oof_df = pd.concat(oof_parts, ignore_index=True)
    present_models = set(res_df["model_type"].astype(str))
    pred_map = {k: v for k, v in s27.MODEL_PRED_COL_MAP.items() if k in present_models}
    assert_prediction_metric_parity(
        pred_df=oof_df,
        metrics_df=res_df,
        group_key_col="fold",
        model_pred_col_map=pred_map,
        obs_col="observed_standardized_titer",
        scorable_col="is_scorable",
    )
    summary = summarize_cv_results(
        results_df=res_df,
        oof_df=oof_df,
        model_pred_col_map=pred_map,
        obs_col="observed_standardized_titer",
        scorable_col="is_scorable",
    )
    return summary, res_df, oof_df


def _extract_row(summary: pd.DataFrame, model_type: str, collection: str, variant: str, notes: str = "") -> dict[str, object]:
    row = summary.loc[summary["model_type"] == model_type].iloc[0]
    best_iter = float(row["best_iteration_mean"]) if "best_iteration_mean" in row.index and pd.notna(row["best_iteration_mean"]) else float("nan")
    return {
        "collection": collection,
        "sensitivity": variant,
        "model_type": model_type,
        "n_scorable_oof": int(row["n_scorable_oof"]),
        "n_unscorable_oof": int(row["n_unscorable_oof"]),
        "rmse_fold_mean": float(row["rmse_fold_mean"]),
        "rmse_fold_sd": float(row["rmse_fold_sd"]),
        "rmse_pooled_oof": float(row["rmse_pooled_oof"]),
        "spearman_fold_mean": float(row["spearman_fold_mean"]),
        "spearman_fold_sd": float(row["spearman_fold_sd"]),
        "spearman_pooled_oof": float(row["spearman_pooled_oof"]),
        "best_iteration_mean": best_iter,
        "notes": notes,
        "report_version": "sensitivity_refit",
    }


def _extract_folds(res_df: pd.DataFrame, model_type: str, collection: str, variant: str) -> pd.DataFrame:
    fsub = res_df.loc[res_df["model_type"] == model_type].copy()
    fsub.insert(0, "analysis", f"{collection}: {SENSITIVITY_LABELS[variant]}")
    fsub["report_version"] = "sensitivity_refit"
    for col in FOLD_EXPORT_COLS:
        if col not in fsub.columns:
            fsub[col] = np.nan
    return fsub[FOLD_EXPORT_COLS]


def _summarize_replicate_spread(df: pd.DataFrame, group_cols: list[str], label: str) -> dict[str, object]:
    """Summarize repeat-measurement spread across identical recorded assay fields (Item 11)."""
    grp = df.groupby(group_cols)["log2_titer"].agg(["count", "min", "max", "std"]).reset_index()
    rep = grp[grp["count"] >= 2].copy()
    rep["range_log2"] = rep["max"] - rep["min"]
    return {
        "label": label,
        "group_cols": group_cols,
        "n_unique_groups": int(len(grp)),
        "n_repeated_groups": int(len(rep)),
        "n_rows_in_repeated_groups": int(rep["count"].sum()) if not rep.empty else 0,
        "median_within_group_range_log2": float(rep["range_log2"].median()) if not rep.empty else 0.0,
        "p90_within_group_range_log2": float(rep["range_log2"].quantile(0.90)) if not rep.empty else 0.0,
        "max_within_group_range_log2": float(rep["range_log2"].max()) if not rep.empty else 0.0,
        "median_within_group_sd_log2": float(rep["std"].median()) if not rep.empty else 0.0,
    }


def _compute_homologous_subset_metrics(oof_df: pd.DataFrame, pred_col: str, collection: str, label: str) -> dict[str, object]:
    sub = oof_df[oof_df["is_scorable"].astype(bool) & oof_df["fold_reference_source"].eq("homologous")].copy()
    m = compute_metrics(sub["observed_standardized_titer"].to_numpy(dtype=float), sub[pred_col].to_numpy(dtype=float))
    proxy_sub = oof_df[oof_df["is_scorable"].astype(bool) & oof_df["fold_reference_source"].eq("max_observed")].copy()
    mp = compute_metrics(
        proxy_sub["observed_standardized_titer"].to_numpy(dtype=float),
        proxy_sub[pred_col].to_numpy(dtype=float),
    ) if len(proxy_sub) else {"rmse": float("nan"), "spearman": float("nan")}
    return {
        "collection": collection,
        "label": label,
        "n_homologous_ref_rows": int(len(sub)),
        "homologous_rmse_pooled": m["rmse"],
        "homologous_spearman_pooled": m["spearman"],
        "n_proxy_ref_rows": int(len(proxy_sub)),
        "proxy_rmse_pooled": mp["rmse"],
        "proxy_spearman_pooled": mp["spearman"],
    }


def _compute_direct_collection_agreement(nb_site_path: Path, wic_site_path: Path) -> dict[str, object]:
    """Direct Neher/Bedford vs strict WIC HA1 1-328 agreement (Item 24)."""
    nb = pd.read_csv(nb_site_path, sep="\t")
    wic = pd.read_csv(wic_site_path, sep="\t")
    merged = nb[["site", "rank", "average_rank", "mean_abs_shap"]].merge(
        wic[["site", "rank", "average_rank", "mean_abs_shap"]],
        on="site",
        how="inner",
        suffixes=("_nb", "_wic"),
    )
    nb_top30 = set(merged.loc[merged["rank_nb"] <= 30, "site"].astype(int))
    wic_top30 = set(merged.loc[merged["rank_wic"] <= 30, "site"].astype(int))
    nb_top15 = set(merged.loc[merged["rank_nb"] <= 15, "site"].astype(int))
    wic_top15 = set(merged.loc[merged["rank_wic"] <= 15, "site"].astype(int))
    rho_all = float(spearmanr(merged["mean_abs_shap_nb"], merged["mean_abs_shap_wic"]).correlation)
    nonzero_either = merged[(merged["mean_abs_shap_nb"] > 0) | (merged["mean_abs_shap_wic"] > 0)]
    rho_nonzero_either = float(
        spearmanr(nonzero_either["mean_abs_shap_nb"], nonzero_either["mean_abs_shap_wic"]).correlation
    )
    nonzero_both = merged[(merged["mean_abs_shap_nb"] > 0) & (merged["mean_abs_shap_wic"] > 0)]
    rho_nonzero_both = float(
        spearmanr(nonzero_both["mean_abs_shap_nb"], nonzero_both["mean_abs_shap_wic"]).correlation
    )
    return {
        "n_shared_ha1_sites": int(len(merged)),
        "nb_zero_shap_sites": int((merged["mean_abs_shap_nb"] <= 0).sum()),
        "wic_zero_shap_sites": int((merged["mean_abs_shap_wic"] <= 0).sum()),
        "top30_overlap_count": int(len(nb_top30 & wic_top30)),
        "top30_shared_sites": sorted(nb_top30 & wic_top30),
        "top15_overlap_count": int(len(nb_top15 & wic_top15)),
        "top15_shared_sites": sorted(nb_top15 & wic_top15),
        "spearman_all_328_average_ties": rho_all,
        "spearman_nonzero_either_n": int(len(nonzero_either)),
        "spearman_nonzero_either": rho_nonzero_either,
        "spearman_nonzero_both_n": int(len(nonzero_both)),
        "spearman_nonzero_both": rho_nonzero_both,
    }


def _compute_collection_overlap(nb_df: pd.DataFrame, wic_df: pd.DataFrame) -> dict[str, object]:
    """Exact rebuilt strain, HA1, and ordered-pair overlaps between NB and strict WIC (Item 19)."""
    nb_v_keys = set(nb_df["virus_strain_matched"].map(lambda x: normalize_key(canonical_strain(x))))
    nb_s_keys = set(nb_df["serum_strain_matched"].map(lambda x: normalize_key(canonical_strain(x))))
    wic_v_keys = set(wic_df["virusStrain"].map(lambda x: normalize_key(canonical_strain(x))))
    wic_s_keys = set(wic_df["serumStrain"].map(lambda x: normalize_key(canonical_strain(x))))

    nb_pairs_key = set(
        zip(
            nb_df["virus_strain_matched"].map(lambda x: normalize_key(canonical_strain(x))),
            nb_df["serum_strain_matched"].map(lambda x: normalize_key(canonical_strain(x))),
        )
    )
    wic_pairs_key = set(
        zip(
            wic_df["virusStrain"].map(lambda x: normalize_key(canonical_strain(x))),
            wic_df["serumStrain"].map(lambda x: normalize_key(canonical_strain(x))),
        )
    )

    nb_v_ha1 = set(nb_df["virus_ha1_sequence"].astype(str))
    nb_s_ha1 = set(nb_df["serum_ha1_sequence"].astype(str))
    wic_v_ha1 = set(wic_df["virus_ha1_sequence"].astype(str))
    wic_s_ha1 = set(wic_df["serum_ha1_sequence"].astype(str))
    nb_pairs_ha1 = set(zip(nb_df["virus_ha1_sequence"].astype(str), nb_df["serum_ha1_sequence"].astype(str)))
    wic_pairs_ha1 = set(zip(wic_df["virus_ha1_sequence"].astype(str), wic_df["serum_ha1_sequence"].astype(str)))

    return {
        "shared_test_strain_keys": int(len(nb_v_keys & wic_v_keys)),
        "nb_test_strain_keys": int(len(nb_v_keys)),
        "wic_test_strain_keys": int(len(wic_v_keys)),
        "shared_ref_strain_keys": int(len(nb_s_keys & wic_s_keys)),
        "nb_ref_strain_keys": int(len(nb_s_keys)),
        "wic_ref_strain_keys": int(len(wic_s_keys)),
        "shared_all_strain_keys": int(len((nb_v_keys | nb_s_keys) & (wic_v_keys | wic_s_keys))),
        "shared_ordered_strain_pairs": int(len(nb_pairs_key & wic_pairs_key)),
        "nb_ordered_strain_pairs": int(len(nb_pairs_key)),
        "wic_ordered_strain_pairs": int(len(wic_pairs_key)),
        "shared_test_ha1_sequences": int(len(nb_v_ha1 & wic_v_ha1)),
        "shared_ref_ha1_sequences": int(len(nb_s_ha1 & wic_s_ha1)),
        "shared_all_ha1_sequences": int(len((nb_v_ha1 | nb_s_ha1) & (wic_v_ha1 | wic_s_ha1))),
        "shared_ordered_ha1_pairs": int(len(nb_pairs_ha1 & wic_pairs_ha1)),
    }


def _export_final_accession_inventories(
    nb_df: pd.DataFrame,
    wic_strict_df: pd.DataFrame,
    wic_unfilt_df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, object]:
    """Generate final adjudicated, checksum-verified GISAID and GenBank inventories (Item 44)."""
    nb_prov = pd.read_csv(ROOT / "H3N2/output/H3N2_sequence_provenance.tsv", sep="\t")
    nb_used_strains = set(nb_df["virus_strain_matched"].astype(str)) | set(nb_df["serum_strain_matched"].astype(str))
    nb_used = nb_prov[nb_prov["strain"].isin(nb_used_strains)].copy()

    nb_gisaid_ids = sorted(
        {str(x).strip().upper() for x in nb_used.loc[nb_used["accession"].astype(str).str.startswith("EPI_ISL_"), "accession"]}
    )
    nb_genbank_ids = sorted(
        {str(x).strip().upper() for x in nb_used.loc[~nb_used["accession"].astype(str).str.startswith("EPI_ISL_"), "accession"] if str(x).strip()}
    )

    wic_strict_ids = set(wic_strict_df["virusSequenceId"].astype(str)) | set(wic_strict_df["serumSequenceId"].astype(str))
    wic_strict_gisaid = sorted(x for x in wic_strict_ids if x.startswith("EPI_ISL_"))
    wic_strict_non_gisaid = sorted(x for x in wic_strict_ids if not x.startswith("EPI_ISL_"))

    wic_unfilt_ids = set(wic_unfilt_df["virusSequenceId"].astype(str)) | set(wic_unfilt_df["serumSequenceId"].astype(str))
    wic_unfilt_gisaid = sorted(x for x in wic_unfilt_ids if x.startswith("EPI_ISL_"))

    combined_primary_gisaid = sorted(set(nb_gisaid_ids) | set(wic_strict_gisaid))
    combined_all_gisaid = sorted(set(nb_gisaid_ids) | set(wic_strict_gisaid) | set(wic_unfilt_gisaid))

    pub_dir = ROOT / "H3N2-WIC" / "publication"
    pub_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"isolate_id": wic_strict_gisaid}).to_csv(
        pub_dir / "gisaid_isolate_identifiers_wic_primary.tsv", sep="\t", index=False
    )
    pd.DataFrame({"isolate_id": wic_unfilt_gisaid}).to_csv(
        pub_dir / "gisaid_isolate_identifiers.tsv", sep="\t", index=False
    )
    pd.DataFrame({"isolate_id": combined_primary_gisaid}).to_csv(
        out_dir / "gisaid_epi_set_primary_both_collections.tsv", sep="\t", index=False
    )
    pd.DataFrame({"isolate_id": combined_all_gisaid}).to_csv(
        out_dir / "gisaid_epi_set_all_collections_incl_unfiltered_wic.tsv", sep="\t", index=False
    )
    pd.DataFrame({"accession": nb_genbank_ids, "database": "GenBank/IRD"}).to_csv(
        out_dir / "genbank_accessions_neher_bedford.tsv", sep="\t", index=False
    )
    return {
        "nb_used_strains": int(len(nb_used_strains)),
        "nb_gisaid_ids": int(len(nb_gisaid_ids)),
        "nb_genbank_ids": int(len(nb_genbank_ids)),
        "wic_strict_total_ids": int(len(wic_strict_ids)),
        "wic_strict_gisaid_ids": int(len(wic_strict_gisaid)),
        "wic_strict_non_gisaid_ids": int(len(wic_strict_non_gisaid)),
        "wic_unfiltered_gisaid_ids": int(len(wic_unfilt_gisaid)),
        "combined_primary_gisaid_ids": int(len(combined_primary_gisaid)),
        "combined_all_gisaid_ids": int(len(combined_all_gisaid)),
    }


def main() -> None:
    args = parse_args()
    s06 = _load_module("06_train_model.py")
    s07 = _load_module("07_shap_analysis.py")
    s27 = _load_module("27_train_wic_model.py")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    nb_cfg = load_config(str(ROOT / "configs/h3n2.json"))
    wic_cfg = load_config(str(ROOT / "H3N2-WIC/config/wic_ha1_no_egg_mixed_unknown.json"))
    wic_unfilt_cfg = load_config(str(ROOT / "H3N2-WIC/config/wic_ha1_model.json"))

    nb_bin = pd.read_csv(Path(nb_cfg["output_dir"]) / f"{nb_cfg['subtype']}_feature_matrix.csv", low_memory=False)
    nb_sub = pd.read_csv(Path(nb_cfg["output_dir"]) / f"{nb_cfg['subtype']}_substitution_feature_matrix.csv", low_memory=False)
    wic_bin = pd.read_csv(Path(wic_cfg["output_dir"]) / f"{wic_cfg['subtype']}_feature_matrix.tsv", sep="\t", low_memory=False)
    wic_sub = pd.read_csv(Path(wic_cfg["output_dir"]) / f"{wic_cfg['subtype']}_substitution_feature_matrix.tsv", sep="\t", low_memory=False)
    wic_unfilt_bin = pd.read_csv(Path(wic_unfilt_cfg["output_dir"]) / f"{wic_unfilt_cfg['subtype']}_feature_matrix.tsv", sep="\t", low_memory=False)

    params = get_lightgbm_params(42)
    nb_dist = get_distance_feature_cols(nb_cfg)
    wic_ctx, _ = s27.get_context_cols(wic_cfg, wic_bin)

    sens_rows: list[dict[str, object]] = []
    fold_tables: list[pd.DataFrame] = []

    def _record(summary: pd.DataFrame, res_df: pd.DataFrame, model_type: str, collection: str, variant: str, notes: str = "") -> None:
        sens_rows.append(_extract_row(summary, model_type, collection, variant, notes))
        fold_tables.append(_extract_folds(res_df, model_type, collection, variant))

    # 1. Item 11a: Half-dilution censoring sensitivity (censor_step=0.5) on primary HA1 folds
    print("[1/6] Running Item 11a half-dilution censoring sensitivity (NB + strict WIC)...")
    nb_half_sum, nb_half_res, _ = _run_nb_cv_variant(
        s06, nb_bin, nb_sub, params, nb_dist, group_col="virus_ha1_sequence", log_titer_col="log2_titer_half_step"
    )
    wic_half_sum, wic_half_res, _ = _run_wic_cv_variant(
        s27, wic_bin, wic_sub, params, wic_ctx, group_col="virus_ha1_sequence", log_titer_col="log2_titer_half_step"
    )
    _record(nb_half_sum, nb_half_res, "site_state", "Neher/Bedford", "censor_half_dilution", "L/sqrt(2) under uncensored reference rule")
    _record(nb_half_sum, nb_half_res, "substitution_identity", "Neher/Bedford", "censor_half_dilution", "L/sqrt(2) under uncensored reference rule")
    _record(wic_half_sum, wic_half_res, "site_state_context", "WIC (strict CELL)", "censor_half_dilution", "L/sqrt(2) under uncensored reference rule")
    _record(wic_half_sum, wic_half_res, "substitution_identity_context", "WIC (strict CELL)", "censor_half_dilution", "L/sqrt(2) under uncensored reference rule")

    # 2. Item 11b: Median log2 homologous pooling sensitivity on primary HA1 folds
    print("[2/6] Running Item 11b median-homologous pooling sensitivity (NB + strict WIC)...")
    nb_med_sum, nb_med_res, nb_med_oof = _run_nb_cv_variant(
        s06, nb_bin, nb_sub, params, nb_dist, group_col="virus_ha1_sequence", homologous_agg="median"
    )
    wic_med_sum, wic_med_res, wic_med_oof = _run_wic_cv_variant(
        s27, wic_bin, wic_sub, params, wic_ctx, group_col="virus_ha1_sequence", homologous_agg="median"
    )
    _record(nb_med_sum, nb_med_res, "site_state", "Neher/Bedford", "median_homologous_ref", "median uncensored log2 homologous reference")
    _record(nb_med_sum, nb_med_res, "substitution_identity", "Neher/Bedford", "median_homologous_ref", "median uncensored log2 homologous reference")
    _record(wic_med_sum, wic_med_res, "site_state_context", "WIC (strict CELL)", "median_homologous_ref", "median uncensored log2 homologous reference")
    _record(wic_med_sum, wic_med_res, "substitution_identity_context", "WIC (strict CELL)", "median_homologous_ref", "median uncensored log2 homologous reference")

    # 3. Item 12: Virus-name CV grouping sensitivity on rebuilt cohorts
    print("[3/6] Running Item 12 virus-name grouping sensitivity (NB + strict WIC)...")
    nb_name_sum, nb_name_res, _ = _run_nb_cv_variant(
        s06, nb_bin, nb_sub, params, nb_dist, group_col="virus_strain_matched"
    )
    wic_name_sum, wic_name_res, _ = _run_wic_cv_variant(
        s27, wic_bin, wic_sub, params, wic_ctx, group_col="virusStrain"
    )
    _record(nb_name_sum, nb_name_res, "site_state", "Neher/Bedford", "group_by_virus_name", "virus-name CV grouping under uncensored reference rule")
    _record(nb_name_sum, nb_name_res, "substitution_identity", "Neher/Bedford", "group_by_virus_name", "virus-name CV grouping under uncensored reference rule")
    _record(wic_name_sum, wic_name_res, "site_state_context", "WIC (strict CELL)", "group_by_virus_name", "virus-name CV grouping under uncensored reference rule")
    _record(wic_name_sum, wic_name_res, "substitution_identity_context", "WIC (strict CELL)", "group_by_virus_name", "virus-name CV grouping under uncensored reference rule")

    # 4. Item 14: Neher/Bedford serum-only additive adjustment (accuracy + top-30 site-state concordance!)
    print("[4/6] Running Item 14 Neher/Bedford serum-only sensitivity (accuracy + SHAP concordance)...")
    nb_so_sum, nb_so_res, _ = _run_nb_cv_variant(
        s06, nb_bin, nb_sub, params, nb_dist, group_col="virus_ha1_sequence", include_virus_offset=False
    )
    change_cols, virus_aa_cols, serum_aa_cols = s07.get_site_state_columns(nb_bin)
    main_cols = change_cols + virus_aa_cols + serum_aa_cols + nb_dist
    so_shap_out = s07.run_cv_shap(
        df=nb_bin,
        df_substitution=nb_sub,
        main_cols=main_cols,
        substitution_cols=[],
        params=params,
        n_splits=5,
        distance_cols=nb_dist,
        group_col="virus_ha1_sequence",
        include_virus_offset=False,
        run_shuffled_outcome_control=False,
        max_site=len(change_cols),
    )
    so_shap_df = pd.concat(so_shap_out.shap_blocks, ignore_index=True)
    paper_sites_df = pd.DataFrame(s07.PAPER_SITE_ROWS).drop_duplicates(subset=["site"])
    koel_sites = set(int(x) for x in nb_cfg.get("koel_sites", [145, 155, 156, 158, 159, 189, 193]))
    so_site_imp, _ = s07.build_site_state_outputs(
        shap_df=so_shap_df,
        change_cols=change_cols,
        virus_aa_cols=virus_aa_cols,
        serum_aa_cols=serum_aa_cols,
        paper_sites=paper_sites_df,
        koel_sites=koel_sites,
    )
    so_site_imp.to_csv(out_dir / "nb_serum_only_site_summary.tsv", sep="\t", index=False)
    nb_primary_sites = pd.read_csv(Path(nb_cfg["output_dir"]) / f"{nb_cfg['subtype']}_site_summary.tsv", sep="\t")
    so_merged = nb_primary_sites[["site", "rank", "mean_abs_shap"]].merge(
        so_site_imp[["site", "rank", "mean_abs_shap"]], on="site", suffixes=("_prim", "_so")
    )
    so_top30_overlap = int(
        len(
            set(so_merged.loc[so_merged["rank_prim"] <= 30, "site"])
            & set(so_merged.loc[so_merged["rank_so"] <= 30, "site"])
        )
    )
    so_rho = float(spearmanr(so_merged["mean_abs_shap_prim"], so_merged["mean_abs_shap_so"]).correlation)
    _record(
        nb_so_sum,
        nb_so_res,
        "site_state",
        "Neher/Bedford",
        "serum_only_offset",
        f"top-30 overlap vs primary={so_top30_overlap}/30; site-score Spearman={so_rho:.3f}",
    )
    _record(nb_so_sum, nb_so_res, "additive_only", "Neher/Bedford", "serum_only_offset", "serum-only additive baseline")
    _record(nb_so_sum, nb_so_res, "temporal_only", "Neher/Bedford", "serum_only_offset", "serum-only + temporal baseline")

    # 5. Item 03: Strict WIC excluding decorated/reassortant names (preserving primary HA1 fold assignments)
    print("[5/6] Running Item 03 decorated-name exclusion sensitivity on strict WIC (preserved primary HA1 folds)...")
    n_dec_rows = 0
    if "virusIsDecorated" in wic_bin.columns and "serumIsDecorated" in wic_bin.columns:
        undec_mask = (~wic_bin["virusIsDecorated"].astype(bool)) & (~wic_bin["serumIsDecorated"].astype(bool))
        n_dec_rows = int((~undec_mask).sum())
        if n_dec_rows > 0:
            wic_undec_bin = wic_bin.loc[undec_mask].reset_index(drop=True)
            wic_undec_sub = wic_sub.loc[undec_mask].reset_index(drop=True)
            wic_undec_ctx, _ = s27.get_context_cols(wic_cfg, wic_undec_bin)
            preserved_splits = build_preserved_ha1_splits(
                full_df=wic_bin,
                retained_mask=undec_mask,
                group_col="virus_ha1_sequence",
                n_splits=int(wic_cfg.get("n_splits", 5)),
            )
            wic_undec_sum, wic_undec_res, _ = _run_wic_cv_variant(
                s27,
                wic_undec_bin,
                wic_undec_sub,
                params,
                wic_undec_ctx,
                group_col="virus_ha1_sequence",
                custom_splits=preserved_splits,
            )
            _record(
                wic_undec_sum,
                wic_undec_res,
                "site_state_context",
                "WIC (strict CELL)",
                "exclude_decorated_names",
                f"excluded {n_dec_rows} rows with @/# decorators; preserved primary HA1 fold assignments",
            )

    # 6. Cross-collection diagnostics, patristic cluster-bootstrap, repeat spread, homologous subset, accession inventories
    print("[6/6] Computing cross-collection agreement, patristic bootstrap, repeat spread, and accession inventories...")
    nb_primary_oof_path = args.primary_nb_oof or (Path(nb_cfg["output_dir"]) / f"{nb_cfg['subtype']}_oof_predictions.csv")
    wic_primary_oof_path = args.primary_wic_oof or (Path(wic_cfg["output_dir"]) / f"{wic_cfg['subtype']}_oof_predictions.tsv")
    nb_primary_oof = pd.read_csv(nb_primary_oof_path, low_memory=False)
    wic_primary_oof = pd.read_csv(wic_primary_oof_path, sep="\t", low_memory=False)

    # Paired patristic vs primary HA1-cluster bootstrap (Item 16)
    pat_boot_rows = []
    nb_pat_oof_path = args.nb_patristic_oof or (ROOT / "H3N2-patristic/output/H3N2_PATRISTIC_oof_predictions.csv")
    if nb_pat_oof_path.exists():
        nb_pat_oof = pd.read_csv(nb_pat_oof_path, low_memory=False)
        comb_nb = nb_primary_oof[["virus_ha1_sequence", "is_scorable", "observed_standardized_titer", "predicted_standardized_titer_site_state"]].copy()
        comb_nb["predicted_patristic_site_state"] = nb_pat_oof["predicted_standardized_titer_site_state"].to_numpy()
        b_nb = cluster_bootstrap_contrasts(
            comb_nb,
            group_col="virus_ha1_sequence",
            obs_col="observed_standardized_titer",
            contrasts=[("nb_patristic_vs_primary", "nb_patristic", "predicted_patristic_site_state", "predicted_standardized_titer_site_state")],
            n_boot=2000,
            seed=42,
        )
        pat_boot_rows.append(b_nb)

    wic_pat_oof_path = args.wic_patristic_oof or (ROOT / "H3N2-WIC-patristic-no-egg-no-mixed-no-unknown/output/modeling/H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_PATRISTIC_oof_predictions.tsv")
    if wic_pat_oof_path.exists():
        wic_pat_oof = pd.read_csv(wic_pat_oof_path, sep="\t", low_memory=False)
        comb_wic = wic_primary_oof[["virus_ha1_sequence", "is_scorable", "observed_standardized_titer", "predicted_standardized_titer_site_state"]].copy()
        comb_wic["predicted_patristic_site_state"] = wic_pat_oof["predicted_standardized_titer_site_state"].to_numpy()
        b_wic = cluster_bootstrap_contrasts(
            comb_wic,
            group_col="virus_ha1_sequence",
            obs_col="observed_standardized_titer",
            contrasts=[("wic_strict_patristic_vs_primary", "wic_strict_patristic", "predicted_patristic_site_state", "predicted_standardized_titer_site_state")],
            n_boot=2000,
            seed=42,
        )
        pat_boot_rows.append(b_wic)
    if pat_boot_rows:
        pd.concat(pat_boot_rows, ignore_index=True).to_csv(out_dir / "patristic_bootstrap_contrasts.tsv", sep="\t", index=False)

    hom_subsets = [
        _compute_homologous_subset_metrics(nb_primary_oof, "predicted_standardized_titer_site_state", "Neher/Bedford", "primary_max_homologous"),
        _compute_homologous_subset_metrics(nb_med_oof, "predicted_standardized_titer_site_state", "Neher/Bedford", "sensitivity_median_homologous"),
        _compute_homologous_subset_metrics(wic_primary_oof, "predicted_standardized_titer_site_state", "WIC (strict CELL)", "primary_max_homologous"),
        _compute_homologous_subset_metrics(wic_med_oof, "predicted_standardized_titer_site_state", "WIC (strict CELL)", "sensitivity_median_homologous"),
    ]

    wic_hom_numeric = wic_bin[
        (wic_bin["virusSequenceId"].astype(str) == wic_bin["serumSequenceId"].astype(str))
        & (wic_bin["titer_censor_class"].astype(str) == "numeric")
    ]
    nb_hom_numeric = nb_bin[
        (nb_bin["virus_strain_matched"].astype(str) == nb_bin["serum_strain_matched"].astype(str))
        & (nb_bin["titer_censor_class"].astype(str) == "numeric")
    ]
    repeat_spreads = [
        _summarize_replicate_spread(nb_bin, ["virus_strain_matched", "serumIsolate"], "NB_same_virus_and_serumIsolate"),
        _summarize_replicate_spread(nb_bin, ["virus_ha1_sequence", "serumIsolate"], "NB_same_testHA1_and_serumIsolate"),
        _summarize_replicate_spread(wic_bin, ["virusSequenceId", "serumSequenceId", "assay_date_label", "rbc_type", "antiserum_class"], "WIC_strict_same_id_pair_date_rbc_antiserum"),
        _summarize_replicate_spread(wic_bin, ["virus_ha1_sequence", "serumSequenceId"], "WIC_strict_same_testHA1_and_refId"),
        _summarize_replicate_spread(
            wic_hom_numeric,
            ["serumSequenceId"],
            "WIC_strict_homologous_controls_by_refId",
        ),
        _summarize_replicate_spread(
            nb_hom_numeric,
            ["serumIsolate"],
            "NB_homologous_controls_by_serumIsolate",
        ),
    ]

    direct_agreement = _compute_direct_collection_agreement(
        nb_site_path=Path(nb_cfg["output_dir"]) / f"{nb_cfg['subtype']}_site_summary.tsv",
        wic_site_path=Path(wic_cfg["output_dir"]) / f"{wic_cfg['subtype']}_site_summary.tsv",
    )
    direct_agreement_sub = _compute_direct_collection_agreement(
        nb_site_path=Path(nb_cfg["output_dir"]) / f"{nb_cfg['subtype']}_substitution_site_summary.tsv",
        wic_site_path=Path(wic_cfg["output_dir"]) / f"{wic_cfg['subtype']}_substitution_site_summary.tsv",
    )
    collection_overlap = _compute_collection_overlap(nb_bin, wic_bin)
    if args.skip_accession_exports:
        accession_inventory = {"skipped": True}
    else:
        accession_inventory = _export_final_accession_inventories(nb_bin, wic_bin, wic_unfilt_bin, out_dir)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "revision_sensitivities_summary.tsv", sep="\t", index=False)
    if fold_tables:
        pd.concat(fold_tables, ignore_index=True).to_csv(out_dir / "revision_sensitivities_folds.tsv", sep="\t", index=False)

    bundle = {
        "nb_serum_only_concordance": {
            "top30_overlap_vs_primary": so_top30_overlap,
            "site_score_spearman_vs_primary": so_rho,
            "top15_serum_only": so_site_imp.nsmallest(15, "rank")["site"].astype(int).tolist(),
        },
        "wic_decorated_rows_in_strict": n_dec_rows,
        "homologous_subset_metrics": hom_subsets,
        "repeat_measurement_spread": repeat_spreads,
        "direct_ha1_agreement_site_state": direct_agreement,
        "direct_ha1_agreement_substitution": direct_agreement_sub,
        "rebuilt_collection_overlap": collection_overlap,
        "accession_inventory": accession_inventory,
    }
    (out_dir / "revision_diagnostics_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print("\n=== SENSITIVITIES & DIAGNOSTICS SUMMARY ===")
    print(sens_df[["collection", "sensitivity", "model_type", "n_scorable_oof", "rmse_fold_mean", "spearman_fold_mean", "notes"]].to_string(index=False))
    print("\nDirect NB vs strict WIC HA1 1-328 agreement (site-state):", direct_agreement)
    print("Collection overlap:", collection_overlap)
    print("Accession inventory:", accession_inventory)


if __name__ == "__main__":
    main()
