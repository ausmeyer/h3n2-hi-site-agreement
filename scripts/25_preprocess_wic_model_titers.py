#!/usr/bin/env python3
"""Preprocess final WIC HI data with strict provenance/passage, HA1 QC, and documented-limit censoring (Items 06-11)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    annotate_homologous_titers,
    append_qc_log,
    classify_raw_titer,
    fit_additive_effects_multi,
    load_config,
    parse_censored_titer,
    read_fasta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="H3N2-WIC/config/wic_ha1_model.json")
    return parser.parse_args()


def normalize_text(value: object, default: str = "UNKNOWN") -> str:
    if pd.isna(value):
        return default
    s = str(value).strip()
    return s if s else default


def normalize_passage(value: object) -> str:
    s = normalize_text(value)
    if s.lower() in {"na", "nan", "none", ""}:
        return "UNKNOWN"
    return s.upper()


def normalize_antiserum(value: object) -> str:
    s = normalize_text(value)
    if s.lower() in {"na", "nan", "none", ""}:
        return "UNKNOWN"
    return s.lower()


def normalize_rbc(value: object) -> str:
    s = normalize_text(value)
    if s.lower() in {"na", "nan", "none", ""}:
        return "UNKNOWN"
    return s


def normalize_assay_date_label(value: object) -> str:
    s = normalize_text(value)
    if s.lower() in {"na", "nan", "none", ""}:
        return "UNKNOWN"
    return s


def parse_rbc_species(rbc: str) -> str:
    lower = rbc.lower()
    if "guinea pig" in lower:
        return "guinea_pig"
    if "human" in lower:
        return "human"
    if "turkey" in lower:
        return "turkey"
    return "unknown"


def parse_oseltamivir_nm(rbc: str) -> float:
    lower = rbc.lower()
    if "without oseltamivir" in lower:
        return 0.0
    if "oseltamivir" not in lower:
        return np.nan
    token = lower.replace("nm", " nm").split()
    for i, part in enumerate(token[:-1]):
        try:
            value = float(part)
        except ValueError:
            continue
        if token[i + 1] == "nm":
            return value
    return np.nan


def extract_assay_year(date_label: str) -> float:
    s = str(date_label or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        yr = int(s[:4])
        if 1900 <= yr <= 2030:
            return float(yr)
    return np.nan


def filter_wic_dataframe(
    df: pd.DataFrame,
    cfg: dict,
    aligned_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply WIC assay-passage, source-passage, HA1 QC, and documented-limit censoring filters cleanly.

    Returns (filtered_df, flow_summary).
    """
    work = df.copy()
    flow: dict[str, object] = {
        "subtype": cfg["subtype"],
        "sequence_matched_input_rows": int(len(work)),
    }

    work["virus_passage_class"] = work["virus_passage"].map(normalize_passage)
    work["reference_passage_class"] = work["reference_passage"].map(normalize_passage)
    work["antiserum_class"] = work["antiserum"].map(normalize_antiserum)
    work["rbc_type"] = work["RBC"].map(normalize_rbc)
    work["rbc_species"] = work["rbc_type"].map(parse_rbc_species)
    work["oseltamivir_nm"] = work["rbc_type"].map(parse_oseltamivir_nm)
    work["oseltamivir_present"] = work["oseltamivir_nm"].fillna(0.0).gt(0).astype(int)
    work["virus_passage_known"] = work["virus_passage_class"].ne("UNKNOWN").astype(int)
    work["reference_passage_known"] = work["reference_passage_class"].ne("UNKNOWN").astype(int)
    work["assay_date_label"] = work["date"].map(normalize_assay_date_label)
    work["assay_year"] = work["assay_date_label"].map(extract_assay_year)
    work["temporal_distance"] = (
        pd.to_numeric(work["virusYear"], errors="coerce") - pd.to_numeric(work["serumYear"], errors="coerce")
    ).abs()

    # Step A: Assay passage filter (Item 08: strict CELL/CELL for primary; none for unfiltered sensitivity)
    require_assay = cfg.get("require_assay_passage_classes")
    exclude_passages = {normalize_passage(v) for v in cfg.get("exclude_passage_classes", [])}
    if require_assay:
        allowed_assay = {normalize_passage(v) for v in require_assay}
        assay_keep = work["virus_passage_class"].isin(allowed_assay) & work["reference_passage_class"].isin(allowed_assay)
        flow["assay_passage_rule"] = f"require_both_in:{sorted(allowed_assay)}"
    elif exclude_passages:
        assay_keep = (
            ~work["virus_passage_class"].isin(exclude_passages)
            & ~work["reference_passage_class"].isin(exclude_passages)
        )
        flow["assay_passage_rule"] = f"exclude_exact:{sorted(exclude_passages)}"
    else:
        assay_keep = pd.Series(True, index=work.index)
        flow["assay_passage_rule"] = "none"

    flow["dropped_by_assay_passage"] = int((~assay_keep).sum())
    work = work.loc[assay_keep].copy()
    flow["retained_after_assay_passage"] = int(len(work))

    # Step B: Source-sequence passage provenance filter (Item 08: strict cell or original for primary)
    require_source = cfg.get("require_source_passage_classes")
    if require_source:
        allowed_source = {str(v).strip().lower() for v in require_source}
        if "virusSourcePassageClass" not in work.columns or "serumSourcePassageClass" not in work.columns:
            raise ValueError(
                "require_source_passage_classes is configured, but virusSourcePassageClass/serumSourcePassageClass "
                "columns are missing from the final HI table. Rerun Stages 22 and 23 first."
            )
        v_src_ok = work["virusSourcePassageClass"].astype(str).str.lower().isin(allowed_source)
        s_src_ok = work["serumSourcePassageClass"].astype(str).str.lower().isin(allowed_source)
        src_keep = v_src_ok & s_src_ok
        flow["source_passage_rule"] = f"require_both_in:{sorted(allowed_source)}"
        flow["dropped_by_source_passage"] = int((~src_keep).sum())
        flow["dropped_source_passage_virus_only"] = int((~v_src_ok & s_src_ok).sum())
        flow["dropped_source_passage_ref_only"] = int((v_src_ok & ~s_src_ok).sum())
        flow["dropped_source_passage_both"] = int((~v_src_ok & ~s_src_ok).sum())
        work = work.loc[src_keep].copy()
    else:
        flow["source_passage_rule"] = "none"
        flow["dropped_by_source_passage"] = 0
    flow["retained_after_source_passage"] = int(len(work))

    # Step C: Item 06 aligned HA1 QC filter (applied BEFORE outcome construction!)
    if aligned_ids is not None:
        v_qc_ok = work["virusSequenceId"].astype(str).isin(aligned_ids)
        s_qc_ok = work["serumSequenceId"].astype(str).isin(aligned_ids)
        qc_keep = v_qc_ok & s_qc_ok
        flow["dropped_by_ha1_qc"] = int((~qc_keep).sum())
        flow["dropped_ha1_qc_virus_only"] = int((~v_qc_ok & s_qc_ok).sum())
        flow["dropped_ha1_qc_ref_only"] = int((v_qc_ok & ~s_qc_ok).sum())
        flow["dropped_ha1_qc_both"] = int((~v_qc_ok & ~s_qc_ok).sum())
        work = work.loc[qc_keep].copy()
    else:
        flow["dropped_by_ha1_qc"] = 0
    flow["retained_after_ha1_qc"] = int(len(work))

    # Step D: Item 11 censoring classification — never invent a limit for bare '<' or '>'!
    classified = work["titer"].map(classify_raw_titer)
    work["titer_raw"] = classified.map(lambda t: t[2])
    work["titer_censor_class"] = classified.map(lambda t: t[0])
    work["titer_limit_numeric"] = classified.map(lambda t: t[1])
    flow["titer_censor_counts_before_exclusion"] = {
        str(k): int(v) for k, v in work["titer_censor_class"].value_counts().items()
    }

    unknown_limit_mask = work["titer_censor_class"].isin({"bare_lt_unknown_limit", "bare_gt_unknown_limit", "invalid"})
    n_unknown_limit = int(unknown_limit_mask.sum())
    flow["excluded_unknown_limit_titers"] = n_unknown_limit
    if cfg.get("exclude_unknown_limit_titers", True) and n_unknown_limit > 0:
        work = work.loc[~unknown_limit_mask].copy()
    flow["retained_numeric_eligible_rows"] = int(len(work))

    censor_step = float(cfg.get("censor_step", 1.0))
    work["titer_numeric"] = work["titer_raw"].map(lambda s: parse_censored_titer(s, censor_step=censor_step))
    work["titer_numeric_half_step"] = work["titer_raw"].map(lambda s: parse_censored_titer(s, censor_step=0.5))
    if (work["titer_numeric"] <= 0).any():
        raise ValueError("Non-positive WIC titers encountered after censoring conversion.")
    work["log2_titer"] = np.log2(work["titer_numeric"])
    work["log2_titer_half_step"] = np.log2(work["titer_numeric_half_step"])

    # Record host composition (Item 18) and year spans (Item 09)
    flow["antiserum_class_counts"] = {str(k): int(v) for k, v in work["antiserum_class"].value_counts().items()}
    flow["assay_year_min"] = int(work["assay_year"].min()) if work["assay_year"].notna().any() else None
    flow["assay_year_max"] = int(work["assay_year"].max()) if work["assay_year"].notna().any() else None
    v_yrs = pd.to_numeric(work["virusYear"], errors="coerce")
    s_yrs = pd.to_numeric(work["serumYear"], errors="coerce")
    flow["virus_year_min"] = int(v_yrs.min()) if v_yrs.notna().any() else None
    flow["virus_year_max"] = int(v_yrs.max()) if v_yrs.notna().any() else None
    flow["serum_year_min"] = int(s_yrs.min()) if s_yrs.notna().any() else None
    flow["serum_year_max"] = int(s_yrs.max()) if s_yrs.notna().any() else None
    flow["decorated_virus_rows"] = int(work["virusIsDecorated"].sum()) if "virusIsDecorated" in work.columns else 0
    flow["decorated_reference_rows"] = int(work["serumIsDecorated"].sum()) if "serumIsDecorated" in work.columns else 0
    flow["censor_step_primary"] = censor_step
    flow["homologous_agg_primary"] = str(cfg.get("homologous_agg", "max"))
    return work, flow


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    df = pd.read_csv(cfg["final_hi_path"], sep="\t", low_memory=False)
    aligned_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA1_aligned.fasta"
    if not aligned_path.exists():
        raise FileNotFoundError(f"Aligned QC-passing HA1 FASTA not found: {aligned_path}")
    aligned_ids = set(read_fasta(str(aligned_path)).keys())

    filtered, flow = filter_wic_dataframe(df=df, cfg=cfg, aligned_ids=aligned_ids)

    # Merge upstream Stage 23 match flow if available for complete Table S3 traceability (Item 09).
    match_flow_path = Path(cfg["data_dir"]) / "output" / "H3N2_WIC_sequence_match_flow.json"
    if match_flow_path.exists():
        flow["upstream_match_flow"] = json.loads(match_flow_path.read_text(encoding="utf-8"))

    # Descriptive full-cohort standardization & additive fit (CV recomputes strictly within each split, Item 10).
    standardized = annotate_homologous_titers(
        df=filtered,
        serum_id_col="serumSequenceId",
        serum_strain_col="serumSequenceId",
        virus_strain_col="virusSequenceId",
        log_titer_col="log2_titer",
        fallback=str(cfg.get("homologous_fallback", "max_observed")),
        homologous_agg=str(cfg.get("homologous_agg", "max")),
    )

    additive_factor_cols = [
        "serumSequenceId",
        "assay_date_label",
        "virus_passage_class",
        "reference_passage_class",
        "antiserum_class",
        "rbc_type",
    ]
    additive = fit_additive_effects_multi(
        df=standardized,
        target_col="standardized_titer",
        factor_cols=additive_factor_cols,
    )
    standardized["context_additive_intercept"] = float(additive["intercept"])
    standardized["context_additive_fitted"] = additive["fitted"]
    standardized["context_corrected_titer"] = additive["residual"]

    out_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_matched_titers.tsv"
    standardized.to_csv(out_path, sep="\t", index=False)

    additive_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_context_additive_effects.json"
    with open(additive_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "intercept": float(additive["intercept"]),
                "factor_cols": additive["factor_cols"],
                "requested_factor_cols": additive["requested_factor_cols"],
                "dropped_constant_factor_cols": additive["dropped_constant_factor_cols"],
                "factor_effects": additive["factor_effects"],
                "n_rows": int(additive["n_rows"]),
                "n_factors": int(additive["n_factors"]),
                "n_levels_total": int(additive["n_levels_total"]),
            },
            f,
            indent=2,
        )

    flow["active_additive_factor_cols"] = additive["factor_cols"]
    flow["dropped_constant_additive_factor_cols"] = additive["dropped_constant_factor_cols"]
    flow_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_cohort_flow.json"
    flow_out.write_text(json.dumps(flow, indent=2), encoding="utf-8")

    proxy_counts = dict(standardized["homologous_titer_source"].value_counts())
    lines = [
        f"Input sequence-matched HI rows: {flow['sequence_matched_input_rows']}",
        f"Assay passage rule ({flow['assay_passage_rule']}): dropped {flow['dropped_by_assay_passage']} -> retained {flow['retained_after_assay_passage']}",
        f"Source passage rule ({flow['source_passage_rule']}): dropped {flow['dropped_by_source_passage']} -> retained {flow['retained_after_source_passage']}",
        f"HA1 alignment QC filter: dropped {flow['dropped_by_ha1_qc']} -> retained {flow['retained_after_ha1_qc']}",
        f"Excluded unknown-limit bare '</>' titers: {flow['excluded_unknown_limit_titers']} -> numeric eligible {flow['retained_numeric_eligible_rows']}",
        f"Titer censoring counts before exclusion: {flow['titer_censor_counts_before_exclusion']}",
        f"Antiserum host counts: {flow['antiserum_class_counts']}",
        f"Assay years: {flow['assay_year_min']}-{flow['assay_year_max']}; virus years: {flow['virus_year_min']}-{flow['virus_year_max']}",
        f"Active context additive factors: {additive['factor_cols']} (dropped constant: {additive['dropped_constant_factor_cols']})",
        f"Descriptive full-cohort homologous proxy counts (not used in CV): {proxy_counts}",
        f"Cohort flow JSON: {flow_out}",
        f"Matched titers output: {out_path}",
    ]
    append_qc_log(cfg, "25_preprocess_wic_model_titers", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
