#!/usr/bin/env python3
"""Build paper-style standardized titers and additive serum/virus effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    annotate_homologous_titers,
    append_qc_log,
    build_lab_from_source,
    classify_raw_titer,
    fit_additive_effects,
    load_config,
    parse_censored_titer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h3n2.json")
    parser.add_argument(
        "--serum-id-column",
        default="serumIsolate",
        help="Column used for serum potency estimation.",
    )
    parser.add_argument(
        "--homologous-fallback",
        default=None,
        help="Fallback for sera without a homologous measurement. Defaults to config value.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    matched_path = f"{cfg['output_dir']}/{cfg['subtype']}_matched_pairs.csv"
    df = pd.read_csv(matched_path)

    if args.serum_id_column not in df.columns:
        raise ValueError(f"serum id column not found: {args.serum_id_column}")

    classified = df["titer"].map(classify_raw_titer)
    df["titer_raw"] = classified.map(lambda t: t[2])
    df["titer_censor_class"] = classified.map(lambda t: t[0])
    df["titer_limit_numeric"] = classified.map(lambda t: t[1])

    censor_counts_before = {str(k): int(v) for k, v in df["titer_censor_class"].value_counts().items()}
    unknown_limit_mask = df["titer_censor_class"].isin({"bare_lt_unknown_limit", "bare_gt_unknown_limit", "invalid"})
    n_unknown_limit = int(unknown_limit_mask.sum())
    if cfg.get("exclude_unknown_limit_titers", True) and n_unknown_limit > 0:
        df = df.loc[~unknown_limit_mask].copy()

    censor_step = float(cfg.get("censor_step", 1.0))
    df["titer_numeric"] = df["titer_raw"].map(lambda s: parse_censored_titer(s, censor_step=censor_step))
    df["titer_numeric_half_step"] = df["titer_raw"].map(lambda s: parse_censored_titer(s, censor_step=0.5))
    if (df["titer_numeric"] <= 0).any():
        raise ValueError("Non-positive titer values encountered after censoring conversion.")

    df["log2_titer"] = np.log2(df["titer_numeric"])
    df["log2_titer_half_step"] = np.log2(df["titer_numeric_half_step"])
    df["lab"] = df["source"].astype(str).map(build_lab_from_source)
    fallback = args.homologous_fallback or str(cfg.get("homologous_fallback", "max_observed"))
    homologous_agg = str(cfg.get("homologous_agg", "max"))

    # Descriptive full-cohort standardization & additive fit (used only for full-cohort
    # diagnostics; CV training/scoring recomputes reference titers strictly inside each split).
    standardized = annotate_homologous_titers(
        df=df,
        serum_id_col=args.serum_id_column,
        serum_strain_col="serum_strain_matched",
        virus_strain_col="virus_strain_matched",
        log_titer_col="log2_titer",
        fallback=fallback,
        homologous_agg=homologous_agg,
    )

    additive = fit_additive_effects(
        df=standardized,
        target_col="standardized_titer",
        virus_col="virus_strain_matched",
        serum_col=args.serum_id_column,
    )
    standardized["serum_potency"] = standardized[args.serum_id_column].map(additive["serum_effects"])
    standardized["virus_avidity"] = standardized["virus_strain_matched"].map(additive["virus_effects"])
    standardized["additive_intercept"] = additive["intercept"]
    standardized["additive_fitted"] = additive["fitted"]
    standardized["corrected_titer"] = additive["residual"]

    out_path = f"{cfg['output_dir']}/{cfg['subtype']}_matched_titers.csv"
    standardized.to_csv(out_path, index=False)

    flow_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_cohort_flow.json"
    flow_data = json.loads(flow_path.read_text(encoding="utf-8")) if flow_path.exists() else {}
    flow_data.update(
        {
            "titer_censor_counts_before_exclusion": censor_counts_before,
            "excluded_unknown_limit_titers": n_unknown_limit,
            "numeric_eligible_rows": int(len(standardized)),
            "censor_step_primary": censor_step,
            "homologous_agg_primary": homologous_agg,
            "virus_year_min": int(pd.to_numeric(standardized["virusYear"], errors="coerce").min()),
            "virus_year_max": int(pd.to_numeric(standardized["virusYear"], errors="coerce").max()),
            "serum_year_min": int(pd.to_numeric(standardized["serumYear"], errors="coerce").min()),
            "serum_year_max": int(pd.to_numeric(standardized["serumYear"], errors="coerce").max()),
        }
    )
    flow_path.write_text(json.dumps(flow_data, indent=2), encoding="utf-8")

    n_lt = int(standardized["titer_censor_class"].eq("below_stated_limit").sum())
    n_gt = int(standardized["titer_censor_class"].eq("above_stated_limit").sum())
    proxy_counts = dict(standardized["homologous_titer_source"].value_counts())

    lines = [
        f"Input matched rows: {len(standardized) + n_unknown_limit}",
        f"Excluded unknown-limit bare '</>' rows: {n_unknown_limit}",
        f"Numeric eligible rows retained: {len(standardized)}",
        f"Censored titers '<L' (stated limit): {n_lt}",
        f"Censored titers '>U' (stated limit): {n_gt}",
        f"Censoring step (dilutions): primary={censor_step}, sensitivity=0.5",
        f"Serum ID column: {args.serum_id_column}",
        f"Homologous fallback mode: {fallback} (agg={homologous_agg})",
        f"Descriptive full-cohort homologous proxy counts (not used in CV): {proxy_counts}",
        f"Descriptive standardized titer mean: {standardized['standardized_titer'].mean():.6f}",
        f"Descriptive standardized titer std: {standardized['standardized_titer'].std():.6f}",
        f"Additive intercept: {additive['intercept']:.6f}",
        f"Additive sera: {additive['n_sera']}",
        f"Additive viruses: {additive['n_viruses']}",
        f"Descriptive corrected titer mean: {standardized['corrected_titer'].mean():.6f}",
        f"Descriptive corrected titer std: {standardized['corrected_titer'].std():.6f}",
        f"Lab counts: {dict(standardized['lab'].value_counts())}",
        f"Output: {out_path}",
    ]
    append_qc_log(cfg, "04_preprocess_titers", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
