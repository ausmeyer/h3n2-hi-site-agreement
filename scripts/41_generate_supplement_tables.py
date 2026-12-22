#!/usr/bin/env python3
"""Generate all supplementary tables and clean permitted aggregate TSVs (Items 09, 15-16, 20-25, 28, 40-41)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_sites import HARVEY2023_PIP95_SITE_ROWS, KOEL2013_H3_SITE_ROWS, NEHER2016_H3_SITE_ROWS, SHAH2024_H3_SITE_ROWS


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "tables"
MASTER_TABLE = OUT_DIR / "site_model_literature_comparison.tsv"
PRIMARY_REFIT_SUBDIRS = {"nb": "neher_bedford", "wic_strict": "strict_wic"}
SENSITIVITY_LABELS = {
    "censor_half_dilution": "Half-dilution censoring (L/sqrt(2))",
    "median_homologous_ref": "Median log2 homologous reference",
    "group_by_virus_name": "Grouped by virus name (legacy)",
    "serum_only_offset": "Serum-only additive offset",
    "exclude_decorated_names": "Exclude @/# decorated names",
}

KOEL_SET = {int(r["site"]) for r in KOEL2013_H3_SITE_ROWS}
NEHER_SET = {int(r["site"]) for r in NEHER2016_H3_SITE_ROWS}
HARVEY_SET = {int(r["site"]) for r in HARVEY2023_PIP95_SITE_ROWS}
SHAH_SET = {int(r["site"]) for r in SHAH2024_H3_SITE_ROWS}

REUSABLE_SHAP_TABLES = [
    (
        ROOT / "H3N2" / "output" / "H3N2_reusable_shap_values.tsv",
        OUT_DIR / "table_s4_neher_bedford_shap_values.tsv",
    ),
    (
        ROOT
        / "H3N2-WIC-no-egg-no-mixed-no-unknown"
        / "output"
        / "modeling"
        / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_reusable_shap_values.tsv",
        OUT_DIR / "table_s5_wic_filtered_shap_values.tsv",
    ),
]

ANALYSES = [
    {
        "id": "nb",
        "label": "Neher/Bedford",
        "cv_path": ROOT / "H3N2" / "output" / "H3N2_cv_summary.csv",
        "cv_folds_path": ROOT / "H3N2" / "output" / "H3N2_cv_results.csv",
        "sep": ",",
        "site_rank_col": "h3n2_site_state_rank",
        "sub_rank_col": "h3n2_substitution_rank",
        "controls_path": ROOT / "H3N2" / "output" / "H3N2_outcome_free_site_controls.tsv",
        "models_order": [
            ("additive_only", "Potency + avidity only"),
            ("temporal_only", "Temporal distance only"),
            ("ha1_distance_only", "HA1 mismatch count + time"),
            ("ridge_site_state", "Ridge site-state + time"),
            ("randomized_binary", "Shuffled site changes + time"),
            ("shuffled_outcome", "Shuffled outcome (site-state)"),
            ("binary_site", "Binary mismatch + time"),
            ("site_state", "Site-state + time (primary)"),
            ("substitution_identity", "Substitution + time"),
        ],
        "primary_only_models": [("site_state", "Site-state"), ("substitution_identity", "Substitution")],
    },
    {
        "id": "wic_strict",
        "label": "WIC (strict CELL)",
        "cv_path": ROOT
        / "H3N2-WIC-no-egg-no-mixed-no-unknown"
        / "output"
        / "modeling"
        / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_cv_summary.tsv",
        "cv_folds_path": ROOT
        / "H3N2-WIC-no-egg-no-mixed-no-unknown"
        / "output"
        / "modeling"
        / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_cv_results.tsv",
        "sep": "\t",
        "site_rank_col": "wic_filtered_site_state_rank",
        "sub_rank_col": "wic_filtered_substitution_rank",
        "controls_path": ROOT
        / "H3N2-WIC-no-egg-no-mixed-no-unknown"
        / "output"
        / "modeling"
        / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_outcome_free_site_controls.tsv",
        "models_order": [
            ("additive_only", "Context additive only"),
            ("context_only", "Context only"),
            ("ha1_distance_context", "HA1 mismatch count + context"),
            ("ridge_site_state_context", "Ridge site-state + context"),
            ("randomized_binary_context", "Shuffled site changes + context"),
            ("shuffled_outcome_context", "Shuffled outcome (site-state)"),
            ("binary_site_context", "Binary mismatch + context"),
            ("site_state_context", "Site-state + context (primary)"),
            ("substitution_identity_context", "Substitution + context"),
        ],
        "primary_only_models": [("site_state_context", "Site-state"), ("substitution_identity_context", "Substitution")],
    },
    {
        "id": "nb_patristic",
        "label": "Neher/Bedford + patristic",
        "cv_path": ROOT / "H3N2-patristic" / "output" / "H3N2_PATRISTIC_cv_summary.csv",
        "cv_folds_path": ROOT / "H3N2-patristic" / "output" / "H3N2_PATRISTIC_cv_results.csv",
        "sep": ",",
        "site_rank_col": "h3n2_patristic_site_state_rank",
        "sub_rank_col": "h3n2_patristic_substitution_rank",
        "controls_path": None,
        "models_order": [
            ("site_state", "Site-state + time + patristic"),
            ("substitution_identity", "Substitution + time + patristic"),
        ],
        "primary_only_models": [("site_state", "Site-state"), ("substitution_identity", "Substitution")],
    },
    {
        "id": "wic_strict_patristic",
        "label": "WIC (strict CELL) + patristic",
        "cv_path": ROOT
        / "H3N2-WIC-patristic-no-egg-no-mixed-no-unknown"
        / "output"
        / "modeling"
        / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_PATRISTIC_cv_summary.tsv",
        "cv_folds_path": ROOT
        / "H3N2-WIC-patristic-no-egg-no-mixed-no-unknown"
        / "output"
        / "modeling"
        / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_PATRISTIC_cv_results.tsv",
        "sep": "\t",
        "site_rank_col": "wic_filtered_patristic_site_state_rank",
        "sub_rank_col": "wic_filtered_patristic_substitution_rank",
        "controls_path": None,
        "models_order": [
            ("site_state_context", "Site-state + context + patristic"),
            ("substitution_identity_context", "Substitution + context + patristic"),
        ],
        "primary_only_models": [("site_state_context", "Site-state"), ("substitution_identity_context", "Substitution")],
    },
    {
        "id": "wic_unfiltered",
        "label": "WIC (unfiltered, descriptive)",
        "cv_path": ROOT / "H3N2-WIC" / "output" / "modeling" / "H3N2_WIC_HA1_cv_summary.tsv",
        "cv_folds_path": ROOT / "H3N2-WIC" / "output" / "modeling" / "H3N2_WIC_HA1_cv_results.tsv",
        "sep": "\t",
        "site_rank_col": "wic_full_site_state_rank",
        "sub_rank_col": "wic_full_substitution_rank",
        "controls_path": None,
        "models_order": [
            ("context_only", "Context only"),
            ("site_state_context", "Site-state + context"),
            ("substitution_identity_context", "Substitution + context"),
        ],
        "primary_only_models": [("site_state_context", "Site-state"), ("substitution_identity_context", "Substitution")],
    },
    {
        "id": "wic_unfiltered_patristic",
        "label": "WIC (unfiltered) + patristic",
        "cv_path": ROOT / "H3N2-WIC-patristic" / "output" / "modeling" / "H3N2_WIC_HA1_PATRISTIC_cv_summary.tsv",
        "cv_folds_path": ROOT / "H3N2-WIC-patristic" / "output" / "modeling" / "H3N2_WIC_HA1_PATRISTIC_cv_results.tsv",
        "sep": "\t",
        "site_rank_col": "wic_patristic_site_state_rank",
        "sub_rank_col": "wic_patristic_substitution_rank",
        "controls_path": None,
        "models_order": [
            ("site_state_context", "Site-state + context + patristic"),
            ("substitution_identity_context", "Substitution + context + patristic"),
        ],
        "primary_only_models": [("site_state_context", "Site-state"), ("substitution_identity_context", "Substitution")],
    },
]

# Table S6 summarizes selected published comparisons, independently of list membership.
NO_EVIDENCE_SUMMARY = ("Not summarized", "No experimental evidence summarized here.")
SITE_EXPERIMENTAL_EVIDENCE: dict[int, tuple[str, str]] = {
    53: ("HI and neutralization", "Koel et al. (2013, Figs. S5A and S6A) included this position in a separate panel."),
    62: ("HI and neutralization", "Koel et al. (2013, Figs. S5A and S6A) included this position in a separate panel."),
    121: ("HI, combination", "Koel et al. (2013, Fig. S4I) examined a combination of changes."),
    124: ("HI, individual", "Koel et al. (2013, Table S2) reported an individual comparison."),
    133: ("HI, individual", "Koel et al. (2013, Table S2) reported individual comparisons."),
    135: ("HI, individual", "Koel et al. (2013, Fig. S4G and accompanying table) reported an individual comparison."),
    138: ("HI, individual", "Chambers et al. (2015, Table 2) considered increased receptor-binding avidity a likely explanation for the HI result."),
    142: ("HI, individual", "Chambers et al. (2015, Table 2) compared the variant with the parental virus across three antisera."),
    144: ("HI, individual and combined", "Koel et al. (2013, Table S2) reported an individual comparison. Chambers et al. (2015, Table 2) examined a combination."),
    145: ("HI, cluster transition", "Koel et al. (2013, Fig. 2) included this position. The comparison across backgrounds in Koel et al. (2019) applies to their panel."),
    155: ("HI, cluster transition", "Koel et al. (2013, Fig. 2) included this position. Koel et al. (2019) compared genetic backgrounds."),
    156: ("HI, cluster transition", "Koel et al. (2013, Fig. 2 and p. 978) included this position in their seven-position list."),
    158: ("HI, cluster transition", "Koel et al. (2013, Fig. 2 and p. 978) included this position in their seven-position list."),
    159: ("HI, cluster transition", "Koel et al. (2013, Fig. 2) included this position. Chambers et al. (2015, Table 2) used the A/Texas/50/2012 background."),
    160: ("HI, neutralization and binding", "Koel et al. (2013, Table S2) reported an HI comparison. Zost et al. (2017, Figs. 2 and 3) measured neutralization and antibody binding."),
    189: ("HI, cluster transition", "Koel et al. (2013, Fig. 2 and p. 978) included this position in their seven-position list."),
    193: ("HI, cluster transition", "Koel et al. (2013, Fig. 2 and p. 978) included this position in their seven-position list."),
    197: ("HI, individual", "Koel et al. (2013, Table S2) reported an individual comparison."),
    225: ("HI, individual", "Chambers et al. (2015, Tables 1 and 2) distinguished naturally occurring differences from an individual comparison with three antisera."),
    262: ("HI, individual", "Koel et al. (2013, Fig. S4G and accompanying table) reported an individual comparison."),
}


def tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace(">=", "__GEQ__")
        .replace("<=", "__LEQ__")
        .replace("<", r"\textless{}")
        .replace(">", r"\textgreater{}")
        .replace("__GEQ__", r"$\geq$")
        .replace("__LEQ__", r"$\leq$")
    )


def load_cv_summary_table(path: Path, sep: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CV summary not found: {path}")
    return pd.read_csv(path, sep=sep)


def performance_path(
    path: Path,
    analysis_id: str,
    refit_dir: Path | None,
    secondary_refit_dir: Path | None = None,
) -> Path:
    if refit_dir is not None and analysis_id in PRIMARY_REFIT_SUBDIRS:
        return refit_dir / PRIMARY_REFIT_SUBDIRS[analysis_id] / path.name
    if secondary_refit_dir is not None and analysis_id == "wic_unfiltered":
        return secondary_refit_dir / "wic_unfiltered" / path.name
    if secondary_refit_dir is not None and analysis_id == "patristic":
        return secondary_refit_dir / "sensitivities" / path.name
    return path


def refit_sensitivity_tables(refit_dir: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize the saved sensitivity predictions for the models reported in Table S1."""
    if refit_dir is None or not (refit_dir / "site_state_sensitivities").is_dir():
        return pd.DataFrame(), pd.DataFrame()

    from modeling_metrics import compute_metrics, summarize_cv_results

    directory = refit_dir / "site_state_sensitivities"
    observed = "observed_standardized_titer"
    summaries, folds = [], []
    for prefix, cohort, variant, sensitivity, prediction_cols in [
        ("nb", "Neher/Bedford", "serum_only_offset", "serum_only_offset", {
            "site_state": "predicted_standardized_titer_site_state",
            "additive_only": "additive_only_pred",
            "temporal_only": "predicted_standardized_titer_temporal",
        }),
        ("wic", "WIC (strict CELL)", "median_homologous_reference", "median_homologous_ref", {
            "site_state_context": "predicted_standardized_titer_site_state",
            "substitution_identity_context": "predicted_standardized_titer_substitution",
        }),
    ]:
        oof = pd.read_csv(directory / f"{prefix}_{variant}_oof_predictions.tsv.gz", sep="\t",
                          usecols=["fold", "is_scorable", observed, *prediction_cols.values()],
                          float_precision="round_trip")
        if not pd.api.types.is_bool_dtype(oof["is_scorable"]) or set(oof["fold"]) != {1, 2, 3, 4, 5}:
            raise ValueError(f"Invalid eligibility or fold labels for {cohort}, {variant}")
        fold_rows = []
        for fold, held_out in oof.groupby("fold"):
            scored = held_out.loc[held_out["is_scorable"]]
            if scored.empty or not np.isfinite(scored[[observed, *prediction_cols.values()]]).all().all():
                raise ValueError(f"Missing outcome or prediction for {cohort}, {variant}, fold {fold}")
            for model, col in prediction_cols.items():
                fold_rows.append({
                    "model_type": model,
                    "fold": fold,
                    "n_val": len(scored),
                    "n_val_total": len(held_out),
                    "n_val_unscorable": len(held_out) - len(scored),
                    **compute_metrics(scored[observed], scored[col]),
                })
        fold_table = pd.DataFrame(fold_rows)
        summary = summarize_cv_results(fold_table, oof, prediction_cols).set_index("model_type")
        saved = pd.read_csv(directory / f"{prefix}_summary.tsv", sep="\t", float_precision="round_trip")
        saved = saved.loc[saved["variant"].eq(variant)].set_index("model_type", verify_integrity=True)
        np.testing.assert_allclose(
            summary[["n_scorable_oof", "rmse_pooled_oof", "spearman_pooled_oof"]],
            saved.loc[summary.index, ["n_scorable", "rmse_pooled", "spearman_pooled"]],
            rtol=0, atol=1e-12, err_msg=f"Saved summary differs for {cohort}, {variant}",
        )
        summaries.append(summary.loc[list(prediction_cols)].reset_index().assign(
            collection=cohort, sensitivity=sensitivity, report_version="sensitivity_refit"))
        folds.append(fold_table.assign(analysis=f"{cohort}: {SENSITIVITY_LABELS[sensitivity]}",
                                       report_version="sensitivity_refit"))
    return pd.concat(summaries, ignore_index=True), pd.concat(folds, ignore_index=True)


def build_table_s1(
    refit_dir: Path | None = None,
    sensitivity_summary: pd.DataFrame | None = None,
    secondary_refit_dir: Path | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for analysis in ANALYSES:
        path = performance_path(analysis["cv_path"], analysis["id"], refit_dir, secondary_refit_dir)
        cv = load_cv_summary_table(path, analysis["sep"])
        for model_type, model_label in analysis["models_order"]:
            sub = cv.loc[cv["model_type"] == model_type]
            if refit_dir is not None and analysis["id"] in PRIMARY_REFIT_SUBDIRS and len(sub) != 1:
                raise ValueError(f"Expected one primary summary for {model_type} in {path}")
            if sub.empty:
                continue
            r = sub.iloc[0]
            if analysis["id"] in PRIMARY_REFIT_SUBDIRS:
                row_version = "primary_refit"
            elif secondary_refit_dir is not None:
                row_version = "sensitivity_refit"
            else:
                row_version = "previous_analysis"
            rows.append(
                {
                    "section": "primary_and_benchmarks" if analysis["id"] in {"nb", "wic_strict"} else "patristic_and_unfiltered",
                    "report_version": row_version,
                    "analysis": analysis["label"],
                    "model_type": model_type,
                    "model": model_label,
                    "n_scorable_oof": int(r["n_scorable_oof"]),
                    "n_unscorable_oof": int(r["n_unscorable_oof"]),
                    "rmse_fold_mean": float(r["rmse_fold_mean"]),
                    "rmse_fold_sd": float(r["rmse_fold_sd"]),
                    "rmse_pooled_oof": float(r["rmse_pooled_oof"]),
                    "spearman_fold_mean": float(r["spearman_fold_mean"]),
                    "spearman_fold_sd": float(r["spearman_fold_sd"]),
                    "spearman_pooled_oof": float(r["spearman_pooled_oof"]),
                    "best_iteration_mean": float(r["best_iteration_mean"]),
                }
            )

    sens_path = OUT_DIR / "revision_sensitivities_summary.tsv"
    sens = pd.DataFrame()
    if secondary_refit_dir is not None:
        sec_sens_path = secondary_refit_dir / "sensitivities" / "remaining_11_sensitivities_summary.tsv"
        if not sec_sens_path.exists():
            raise FileNotFoundError(f"Missing secondary sensitivity summary: {sec_sens_path}")
        sec_sens = pd.read_csv(sec_sens_path, sep="\t")
        if "report_version" not in sec_sens.columns:
            sec_sens["report_version"] = "sensitivity_refit"
        sens = sec_sens
    elif sens_path.exists():
        sens = pd.read_csv(sens_path, sep="\t").assign(report_version="previous_analysis")
    if sensitivity_summary is None:
        sensitivity_summary, _ = refit_sensitivity_tables(refit_dir)
    if not sensitivity_summary.empty:
        sens = pd.concat([sensitivity_summary, sens], ignore_index=True).drop_duplicates(
            ["collection", "sensitivity", "model_type"], keep="first")
    if secondary_refit_dir is not None and not sens.empty:
        sens_order = {k: i for i, k in enumerate(SENSITIVITY_LABELS)}
        coll_order = {"Neher/Bedford": 0, "WIC (strict CELL)": 1}
        sens = sens.assign(
            _so=sens["sensitivity"].map(lambda s: sens_order.get(str(s), 99)),
            _co=sens["collection"].map(lambda c: coll_order.get(str(c), 99)),
        ).sort_values(["_so", "_co"], kind="stable").drop(columns=["_so", "_co"]).reset_index(drop=True)
    if not sens.empty:
        model_short = {
            "site_state": "Site-state",
            "site_state_context": "Site-state",
            "substitution_identity": "Substitution",
            "substitution_identity_context": "Substitution",
            "additive_only": "Additive only",
            "temporal_only": "Temporal only",
        }
        for r in sens.itertuples(index=False):
            s_lbl = SENSITIVITY_LABELS.get(str(r.sensitivity), str(r.sensitivity))
            m_lbl = model_short.get(str(r.model_type), str(r.model_type))
            rows.append(
                {
                    "section": "methodological_sensitivities",
                    "report_version": r.report_version,
                    "analysis": f"{r.collection}: {s_lbl}",
                    "model_type": str(r.model_type),
                    "model": m_lbl,
                    "n_scorable_oof": int(r.n_scorable_oof),
                    "n_unscorable_oof": int(r.n_unscorable_oof),
                    "rmse_fold_mean": float(r.rmse_fold_mean),
                    "rmse_fold_sd": float(r.rmse_fold_sd),
                    "rmse_pooled_oof": float(r.rmse_pooled_oof),
                    "spearman_fold_mean": float(r.spearman_fold_mean),
                    "spearman_fold_sd": float(r.spearman_fold_sd),
                    "spearman_pooled_oof": float(r.spearman_pooled_oof),
                    "best_iteration_mean": float("nan"),
                }
            )
    result = pd.DataFrame(rows)
    version = result.pop("report_version")
    if refit_dir is None:
        return result
    result["report_version"] = version
    order = {"primary_refit": 0, "sensitivity_refit": 1, "previous_analysis": 2}
    return result.sort_values("report_version", key=lambda s: s.map(order), kind="stable", ignore_index=True)


def write_table_s1_tex(df: pd.DataFrame, out_path: Path) -> None:
    headings = [
        r"\toprule",
        r"Analysis & Model & Scorable & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{Spearman $\rho$} \\",
        r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r" & & assays & Fold mean $\pm$ SD & Pooled & Fold mean $\pm$ SD & Pooled \\",
        r"\midrule",
    ]
    section_labels = {
        "primary_and_benchmarks": "Primary cohorts and benchmarks",
        "patristic_and_unfiltered": "Patristic and unfiltered WIC analyses",
        "methodological_sensitivities": "Methodological sensitivities",
    }
    has_previous = "report_version" in df and df["report_version"].eq("previous_analysis").any()
    version_note = r" A superscript a identifies estimates from the previous analysis." if has_previous else ""
    continuation = r"Table \thetable\ continued." + version_note
    lines = [
        r"\begingroup\singlespacing\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}p{.23\linewidth}rrrrr@{}}",
        r"\caption{Five-fold cross-validation performance. Fold means and standard deviations give equal weight to each fold. Pooled RMSE ($\log_2$ titer units) and Spearman correlation use all scorable held-out assays. The primary analysis holds out groups with identical test-virus HA1 sequences."
        + version_note + r"}\label{tab:si-model-performance}\\",
        *headings, r"\endfirsthead",
        r"\multicolumn{7}{@{}l}{\textit{" + continuation + r"}}\\",
        *headings, r"\endhead",
        r"\midrule\multicolumn{7}{r@{}}{\textit{Continued on next page}}\\\endfoot",
        r"\bottomrule\endlastfoot",
    ]
    previous_group = None
    for row in df.itertuples(index=False):
        version = getattr(row, "report_version", None)
        group = (row.section, version) if has_previous else (row.section,)
        if group != previous_group:
            if previous_group is not None:
                lines.append(r"\addlinespace[3pt]")
            label = section_labels[row.section]
            if has_previous:
                if version == "sensitivity_refit":
                    label += " (revised analysis)"
                elif version == "previous_analysis":
                    label += " (previous analysis)"
            lines.append(r"\multicolumn{7}{@{}l}{\textbf{" + label + r"}}\\*")
            previous_group = group
        version_mark = r"\textsuperscript{a}" if version == "previous_analysis" else ""
        analysis_label = tex_escape(row.analysis).replace("log2", r"log\textsubscript{2}")
        lines.append(
            f"{analysis_label} & {tex_escape(row.model)}{version_mark} & {int(row.n_scorable_oof):,} & "
            f"{row.rmse_fold_mean:.3f} $\\pm$ {row.rmse_fold_sd:.3f} & {row.rmse_pooled_oof:.3f} & "
            f"{row.spearman_fold_mean:.3f} $\\pm$ {row.spearman_fold_sd:.3f} & {row.spearman_pooled_oof:.3f} \\\\"
        )
    lines.extend([r"\end{longtable}", r"\endgroup"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _count_overlap(top_sites: set[int], ref_sites: set[int]) -> str:
    return f"{len(top_sites & ref_sites)}/{len(ref_sites)}"


S2_REFERENCES = {"koel": KOEL_SET, "neher": NEHER_SET, "harvey": HARVEY_SET, "shah": SHAH_SET}


def _chance_row(label: str, rule: str, eligible: set[int]) -> dict[str, object]:
    """Expected intersection of a uniform 30-position draw with each fixed list."""
    n = len(eligible)
    if n < 30:
        raise ValueError(f"{label}, {rule}: cannot draw 30 distinct positions from {n}")
    row = {"category": "chance_expectation", "analysis": f"{label} chance", "model": rule, "eligible_n": n}
    for key, reference in S2_REFERENCES.items():
        m = len(reference & eligible)
        row[f"{key}_eligible_n"] = m
        row[f"{key}_top30_overlap"] = f"{30 * m / n:.1f}"
    return row


def _apply_benchmark_summary(table: pd.DataFrame, summary: dict) -> None:
    """Use the supplied primary and shuffled overlap counts, retaining earlier secondary results."""
    table["report_version"] = np.where(table["category"].eq("hi_model"), "previous_analysis", "full_cohort")
    for analysis in ANALYSES:
        if analysis["id"] not in PRIMARY_REFIT_SUBDIRS:
            continue
        cohort = summary[PRIMARY_REFIT_SUBDIRS[analysis["id"]]]
        label = analysis["label"]
        for source, name, model in [
            ("primary_site_state", label, "Site-state"),
            ("shuffled_outcome_control", f"{label} control", "Shuffled-outcome SHAP (top 30)"),
        ]:
            match = table["analysis"].eq(name) & table["model"].eq(model)
            if match.sum() != 1:
                raise ValueError(f"Expected one Table S2 row for {name}, {model}")
            for key, reference in S2_REFERENCES.items():
                cell = cohort[source]["top30_overlaps"][key]
                count, total = cell["count"], cell["denominator"]
                if total != len(reference) or not 0 <= count <= min(30, total):
                    raise ValueError(f"Invalid overlap for {name}, {model}, {key}")
                table.loc[match, f"{key}_top30_overlap"] = f"{count}/{total}"
            table.loc[match, "report_version"] = "primary_refit"


def build_table_s2(
    benchmark_summary: Path | None = None,
    secondary_refit_dir: Path | None = None,
) -> pd.DataFrame:
    master = pd.read_csv(MASTER_TABLE, sep="\t")
    rows: list[dict[str, object]] = []

    for analysis in ANALYSES:
        for model_label, rank_col in [("Site-state", analysis["site_rank_col"]), ("Substitution", analysis["sub_rank_col"])]:
            top_sites = set(master.loc[master[rank_col].notna() & (master[rank_col] <= 30), "site"].astype(int))
            rows.append(
                {
                    "category": "hi_model",
                    "analysis": analysis["label"],
                    "model": model_label,
                    "koel_top30_overlap": _count_overlap(top_sites, KOEL_SET),
                    "neher_top30_overlap": _count_overlap(top_sites, NEHER_SET),
                    "harvey_top30_overlap": _count_overlap(top_sites, HARVEY_SET),
                    "shah_top30_overlap": _count_overlap(top_sites, SHAH_SET),
                }
            )

    # Item 22 outcome-free controls + Item 23 polymorphic & MAF>=1% descriptive chance expectations
    for analysis in ANALYSES:
        cpath = analysis.get("controls_path")
        if cpath is None or not Path(cpath).exists():
            continue
        ctrl = pd.read_csv(cpath, sep="\t")
        for ctrl_label, rank_col in [
            ("Mismatch frequency (top 30)", "mismatch_rank"),
            ("Assay-weighted entropy (top 30)", "assay_weighted_entropy_rank"),
            ("Unique-HA1 entropy (top 30)", "unique_ha1_entropy_rank"),
            ("Shuffled-outcome SHAP (top 30)", "shuffled_outcome_rank"),
        ]:
            if rank_col not in ctrl.columns:
                continue
            top_sites = set(ctrl.nsmallest(30, rank_col)["site"].astype(int))
            rows.append(
                {
                    "category": "outcome_free_control",
                    "analysis": f"{analysis['label']} control",
                    "model": ctrl_label,
                    "koel_top30_overlap": _count_overlap(top_sites, KOEL_SET),
                    "neher_top30_overlap": _count_overlap(top_sites, NEHER_SET),
                    "harvey_top30_overlap": _count_overlap(top_sites, HARVEY_SET),
                    "shah_top30_overlap": _count_overlap(top_sites, SHAH_SET),
                }
            )
        for column, rule in [("is_polymorphic", "Polymorphic HA1"), ("is_maf_ge_1pct", "MAF >= 1%")]:
            eligible = set(ctrl.loc[ctrl[column], "site"].astype(int))
            rows.append(_chance_row(analysis["label"], rule, eligible))

    result = pd.DataFrame(rows)
    for col in ["eligible_n", *(f"{key}_eligible_n" for key in S2_REFERENCES)]:
        if col in result:
            result[col] = result[col].astype("Int64")
    if benchmark_summary is not None:
        summary = json.loads(benchmark_summary.read_text(encoding="utf-8"))
        _apply_benchmark_summary(result, summary["item50_benchmark_overlaps_and_eligibility"])
    if secondary_refit_dir is not None:
        if "report_version" not in result.columns:
            result["report_version"] = "full_cohort"
        primary_labels = {a["label"] for a in ANALYSES if a["id"] in PRIMARY_REFIT_SUBDIRS}
        is_hi = result["category"].eq("hi_model")
        result.loc[is_hi & result["analysis"].isin(primary_labels), "report_version"] = "primary_refit"
        result.loc[is_hi & (~result["analysis"].isin(primary_labels)), "report_version"] = "sensitivity_refit"
        is_shuf = result["model"].eq("Shuffled-outcome SHAP (top 30)")
        result.loc[is_shuf, "report_version"] = "primary_refit"
    return result


def write_table_s2_tex(df: pd.DataFrame, out_path: Path) -> None:
    has_previous = "report_version" in df and df["report_version"].eq("previous_analysis").any()
    note = r" Superscript a marks results from the previous analysis." if has_previous else ""
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Overlap of the top 30 positions with four published HI lists. Observed counts use the full published list as the denominator. Koel is experimental. Neher/Bedford, Harvey (PIP $\geq$0.95) and Shah are model-derived. The expected count is $30m/N$, where $m$ is the number of published positions in the eligible set of size $N$ (S1.7)." + note + "}",
        r"\label{tab:si-reference-overlap}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"Collection & Comparison & Koel & Neher & Harvey & Shah \\",
    ]
    headings = {
        "hi_model": "Observed overlap for HI models",
        "outcome_free_control": "Observed overlap for empirical controls",
        "chance_expectation": r"Expected overlap with eligible counts $(m/N)$ in parentheses",
    }
    for category, heading in headings.items():
        block = df.loc[df["category"] == category]
        if block.empty:
            continue
        lines.extend([r"\midrule", r"\multicolumn{6}{@{}l}{\textit{" + heading + r"}} \\"])
        for row in block.itertuples(index=False):
            label = row.analysis.removesuffix(" control").removesuffix(" chance")
            model = tex_escape(row.model.removesuffix(" (top 30)"))
            if getattr(row, "report_version", "") == "previous_analysis":
                model += r"\textsuperscript{a}"
            cells = [tex_escape(label), model]
            for key in S2_REFERENCES:
                value = getattr(row, f"{key}_top30_overlap")
                if category == "chance_expectation":
                    value += f" ({getattr(row, key + '_eligible_n')}/{row.eligible_n})"
                cells.append(value)
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fmt_int(val: object) -> str:
    if val is None or val == "" or pd.isna(val):
        return "--"
    return f"{int(val):,}"


def unfiltered_wic_sources(path: Path) -> tuple[int, int, int]:
    """Count distinct IDs on either side of the retained numeric assays."""
    columns = ["virusSequenceId", "serumSequenceId", "virusSequenceSource", "serumSequenceSource"]
    assays = pd.read_csv(path, sep="\t", usecols=columns, dtype=str)
    sources = pd.concat([
        assays[[side + "SequenceId", side + "SequenceSource"]].set_axis(["id", "source"], axis=1)
        for side in ("virus", "serum")
    ]).drop_duplicates()
    if sources.isna().any().any() or sources["id"].duplicated().any():
        raise ValueError("Missing or conflicting sequence provenance in unfiltered WIC")
    counts = sources["source"].value_counts()
    gisaid = int(counts.get("GISAID", 0))
    repository = int(counts.get("PAPER_REPO_HA1", 0))
    return gisaid, repository, len(sources) - gisaid - repository


def build_table_s3(reference_counts: Path | None = None) -> pd.DataFrame:
    """Auto-generate Table S3 cohort flow & sequence provenance directly from rebuilt pipeline JSONs (Items 09 & 41)."""
    nb_flow = _load_json(ROOT / "H3N2/output/H3N2_cohort_flow.json")
    wic_s_flow = _load_json(
        ROOT / "H3N2-WIC-no-egg-no-mixed-no-unknown/output/modeling/H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_cohort_flow.json"
    )
    wic_u_flow = _load_json(ROOT / "H3N2-WIC/output/modeling/H3N2_WIC_HA1_cohort_flow.json")
    if reference_counts is not None:
        counts = pd.read_csv(reference_counts, sep="\t")
        by_source = counts.loc[counts["variant"].eq("primary")].groupby(
            ["collection", "reference_source"]
        )["n_assays"].sum()
        for label, flow in [("Neher/Bedford", nb_flow), ("Strict WIC", wic_s_flow), ("Unfiltered WIC", wic_u_flow)]:
            homologous = int(by_source[label, "uncensored_homologous"])
            proxy = int(by_source[label, "uncensored_proxy"])
            missing = int(by_source[label, "unscorable"])
            if homologous + proxy + missing != flow["modeled_rows"]:
                raise ValueError(f"Reference counts do not match modeled assays for {label}")
            flow.update(cv_homologous_ref_rows=homologous, cv_proxy_ref_rows=proxy,
                        cv_scorable_oof_rows=homologous + proxy, cv_unscorable_oof_rows=missing)
    diag = _load_json(OUT_DIR / "revision_diagnostics_summary.json")
    acc = diag.get("accession_inventory", {})

    # Read NB sequence provenance breakdown among modeled strains
    nb_prov_counts = {"GISAID": acc.get("nb_gisaid_ids"), "GenBank/IRD": acc.get("nb_genbank_ids")}
    wic_match = wic_s_flow.get("upstream_match_flow", {})
    unfiltered_path = ROOT / "H3N2-WIC/output/modeling/H3N2_WIC_HA1_matched_titers.tsv"
    unfiltered_gisaid = acc.get("wic_unfiltered_gisaid_ids")
    unfiltered_sources = "Includes unannotated Harvey repository IDs"
    if unfiltered_path.exists():
        gisaid, repository, other = unfiltered_wic_sources(unfiltered_path)
        if unfiltered_gisaid is not None and gisaid != unfiltered_gisaid:
            raise ValueError("Unfiltered WIC GISAID count differs from the accession inventory")
        unfiltered_gisaid = gisaid
        unfiltered_sources = f"{repository:,} Harvey repository IDs ({other:,} public fallback)"

    def _antiserum_str(flow: dict, default_text: str = "--") -> str:
        c = flow.get("antiserum_class_counts")
        if not c:
            return default_text
        return ", ".join(f"{k}: {int(v):,}" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))

    def _span(flow: dict, k1: str, k2: str) -> str:
        a, b = flow.get(k1), flow.get(k2)
        if a is None or b is None:
            return "--"
        return f"{int(a)}--{int(b)}"

    rows = [
        ("Raw HI archive rows", _fmt_int(nb_flow.get("raw_hi_rows")), _fmt_int(wic_match.get("raw_hi_rows")), _fmt_int(wic_match.get("raw_hi_rows"))),
        ("Sequence-matched rows (pre-QC)", _fmt_int(nb_flow.get("matched_both_sides_before_ha1_qc")), _fmt_int(wic_s_flow.get("sequence_matched_input_rows")), _fmt_int(wic_u_flow.get("sequence_matched_input_rows"))),
        ("After assay passage filter", "Not applicable (all retained)", _fmt_int(wic_s_flow.get("retained_after_assay_passage")), _fmt_int(wic_u_flow.get("retained_after_assay_passage"))),
        ("After source-sequence passage filter", "Not applicable (unannotated)", _fmt_int(wic_s_flow.get("retained_after_source_passage")), _fmt_int(wic_u_flow.get("retained_after_source_passage"))),
        ("After HA1 1--328 alignment QC (<=5% gap, <=2% ambig.)", _fmt_int(nb_flow.get("matched_both_sides_after_ha1_qc")), _fmt_int(wic_s_flow.get("retained_after_ha1_qc")), _fmt_int(wic_u_flow.get("retained_after_ha1_qc"))),
        ("Excluded unknown-limit bare '<'/'>' titers", _fmt_int(nb_flow.get("excluded_unknown_limit_titers", 0)), _fmt_int(wic_s_flow.get("excluded_unknown_limit_titers", 0)), _fmt_int(wic_u_flow.get("excluded_unknown_limit_titers", 0))),
        ("Modeled numeric-eligible HI rows", _fmt_int(nb_flow.get("modeled_rows")), _fmt_int(wic_s_flow.get("modeled_rows")), _fmt_int(wic_u_flow.get("modeled_rows"))),
        ("Scorable OOF rows in 5-fold exact-HA1 CV", _fmt_int(nb_flow.get("cv_scorable_oof_rows")), _fmt_int(wic_s_flow.get("cv_scorable_oof_rows")), _fmt_int(wic_u_flow.get("cv_scorable_oof_rows"))),
        ("Unscorable OOF rows (no eligible training reference)", _fmt_int(nb_flow.get("cv_unscorable_oof_rows")), _fmt_int(wic_s_flow.get("cv_unscorable_oof_rows")), _fmt_int(wic_u_flow.get("cv_unscorable_oof_rows"))),
        ("OOF rows by training reference (homologous / proxy)", f"{_fmt_int(nb_flow.get('cv_homologous_ref_rows'))} / {_fmt_int(nb_flow.get('cv_proxy_ref_rows'))}", f"{_fmt_int(wic_s_flow.get('cv_homologous_ref_rows'))} / {_fmt_int(wic_s_flow.get('cv_proxy_ref_rows'))}", f"{_fmt_int(wic_u_flow.get('cv_homologous_ref_rows'))} / {_fmt_int(wic_u_flow.get('cv_proxy_ref_rows'))}"),
        ("Distinct named test viruses", _fmt_int(nb_flow.get("distinct_test_virus_names")), _fmt_int(wic_s_flow.get("distinct_test_virus_names")), _fmt_int(wic_u_flow.get("distinct_test_virus_names"))),
        ("Distinct test HA1 1--328 sequences", _fmt_int(nb_flow.get("distinct_test_ha1_sequences")), _fmt_int(wic_s_flow.get("distinct_test_ha1_sequences")), _fmt_int(wic_u_flow.get("distinct_test_ha1_sequences"))),
        ("Distinct named reference strains / sera", f"{_fmt_int(nb_flow.get('distinct_ref_virus_names'))} strains / {_fmt_int(nb_flow.get('distinct_serum_isolates'))} sera", f"{_fmt_int(wic_s_flow.get('distinct_ref_virus_names'))} strains / {_fmt_int(wic_s_flow.get('distinct_ref_sequence_ids'))} IDs", f"{_fmt_int(wic_u_flow.get('distinct_ref_virus_names'))} strains / {_fmt_int(wic_u_flow.get('distinct_ref_sequence_ids'))} IDs"),
        ("Distinct reference HA1 1--328 sequences", _fmt_int(nb_flow.get("distinct_ref_ha1_sequences")), _fmt_int(wic_s_flow.get("distinct_ref_ha1_sequences")), _fmt_int(wic_u_flow.get("distinct_ref_ha1_sequences"))),
        ("Distinct ordered test--ref pairs (by ID)", _fmt_int(nb_flow.get("distinct_ordered_pairs_by_id")), _fmt_int(wic_s_flow.get("distinct_ordered_pairs_by_id")), _fmt_int(wic_u_flow.get("distinct_ordered_pairs_by_id"))),
        ("Distinct ordered test--ref pairs (by HA1)", _fmt_int(nb_flow.get("distinct_ordered_pairs_by_ha1")), _fmt_int(wic_s_flow.get("distinct_ordered_pairs_by_ha1")), _fmt_int(wic_u_flow.get("distinct_ordered_pairs_by_ha1"))),
        ("Repeated ordered pairs (count > 1, by ID / HA1)", f"{_fmt_int(nb_flow.get('repeated_ordered_pairs_by_id'))} / {_fmt_int(nb_flow.get('repeated_ordered_pairs_by_ha1'))}", f"{_fmt_int(wic_s_flow.get('repeated_ordered_pairs_by_id'))} / {_fmt_int(wic_s_flow.get('repeated_ordered_pairs_by_ha1'))}", f"{_fmt_int(wic_u_flow.get('repeated_ordered_pairs_by_id'))} / {_fmt_int(wic_u_flow.get('repeated_ordered_pairs_by_ha1'))}"),
        ("Virus collection year span", _span(nb_flow, "virus_year_min", "virus_year_max"), _span(wic_s_flow, "virus_year_min", "virus_year_max"), _span(wic_u_flow, "virus_year_min", "virus_year_max")),
        ("Assay year span", "Not recorded in archive", _span(wic_s_flow, "assay_year_min", "assay_year_max"), _span(wic_u_flow, "assay_year_min", "assay_year_max")),
        ("Antiserum host labels", "Ferret antisera (archive metadata)", _antiserum_str(wic_s_flow), _antiserum_str(wic_u_flow)),
        ("Unique GISAID EPI_ISL accessions used", _fmt_int(nb_prov_counts["GISAID"]), _fmt_int(acc.get("wic_strict_gisaid_ids")), _fmt_int(unfiltered_gisaid)),
        ("Unique GenBank/IRD or non-GISAID IDs used", f"{_fmt_int(nb_prov_counts['GenBank/IRD'])} GenBank/IRD", _fmt_int(acc.get("wic_strict_non_gisaid_ids")), unfiltered_sources),
    ]
    return pd.DataFrame(rows, columns=["metric", "neher_bedford", "wic_strict_cell", "wic_unfiltered"])


def write_table_s3_tex(df: pd.DataFrame, out_path: Path, *, uncensored_reference: bool = False) -> None:
    reference_note = " Both homologous and proxy training references require an uncensored reading." if uncensored_reference else ""
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Cohort construction and assay eligibility. Sequence IDs and ordered pairs are counted across all modeled assays before fold-specific reference exclusions. Pairs by ID use strain names in Neher/Bedford and sequence IDs in WIC." + reference_note + "}",
        r"\label{tab:si-cohort-flow}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.34\textwidth}*{3}{>{\raggedright\arraybackslash}p{0.20\textwidth}}@{}}",
        r"\toprule",
        r"Stage / metric & Neher/Bedford & WIC (strict CELL) & WIC (unfiltered) \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False):
        lines.append(
            f"{tex_escape(row.metric)} & {tex_escape(row.neher_bedford)} & "
            f"{tex_escape(row.wic_strict_cell)} & {tex_escape(row.wic_unfiltered)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def build_table_s6() -> pd.DataFrame:
    master = pd.read_csv(MASTER_TABLE, sep="\t")
    neher_top = set(master.loc[master["h3n2_site_state_rank"].notna() & (master["h3n2_site_state_rank"] <= 15), "site"].astype(int))
    wic_top = set(master.loc[master["wic_filtered_site_state_rank"].notna() & (master["wic_filtered_site_state_rank"] <= 15), "site"].astype(int))
    sites = sorted(neher_top | wic_top)
    rows: list[dict[str, object]] = []
    for site in sites:
        rec = master.loc[master["site"] == site].iloc[0]
        in_koel = bool(rec["in_koel"]) if pd.notna(rec["in_koel"]) else False
        in_neher = bool(rec["in_neher2016"]) if pd.notna(rec["in_neher2016"]) else False
        in_harvey = bool(rec["in_harvey2023"]) if pd.notna(rec["in_harvey2023"]) else False
        in_shah = bool(rec["in_shah2024"]) if pd.notna(rec["in_shah2024"]) else False

        exp_cat, note = SITE_EXPERIMENTAL_EVIDENCE.get(site, NO_EVIDENCE_SUMMARY)

        rows.append(
            {
                "site": int(site),
                "neher_site_state_rank": int(rec["h3n2_site_state_rank"]) if pd.notna(rec["h3n2_site_state_rank"]) else pd.NA,
                "wic_filtered_site_state_rank": int(rec["wic_filtered_site_state_rank"]) if pd.notna(rec["wic_filtered_site_state_rank"]) else pd.NA,
                "in_koel_experimental": in_koel,
                "in_neher2016_model": in_neher,
                "in_harvey_pip95_model": in_harvey,
                "in_shah2024_model": in_shah,
                "experimental_evidence_category": exp_cat,
                "evidence_note": note,
            }
        )
    return pd.DataFrame(rows)


def write_table_s6_tex(df: pd.DataFrame, out_path: Path) -> None:
    heading = [
        r"\toprule",
        r"Site & \multicolumn{2}{c}{Rank} & \multicolumn{3}{c}{Published model lists} & Experimental & Evidence \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r" & NB & WIC & Neher & Harvey & Shah & evidence & note \\",
        r"\midrule",
    ]
    lines = [
        r"\begingroup\singlespacing\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{longtable}{@{}rrrccc>{\raggedright\arraybackslash}p{.196\linewidth}>{\raggedright\arraybackslash}p{.379\linewidth}@{}}",
        r"\caption{Evidence for the 24 positions in the top 15 of either site-state model. NB denotes Neher/Bedford. The Neher column uses our 15-position selection (S1.7). The Koel flag in the data file refers only to the seven cluster-transition positions. Experimental notes also cover other comparisons and apply to the amino acid differences, virus backgrounds and assays in the cited studies. A missing evidence summary does not imply that a position was never tested.}\label{tab:si-literature-overlap}\\",
        *heading, r"\endfirsthead",
        r"\multicolumn{8}{@{}l}{\textit{Table \thetable\ continued}}\\",
        *heading, r"\endhead",
        r"\midrule\multicolumn{8}{r@{}}{\textit{Continued on next page}}\\\endfoot",
        r"\bottomrule\endlastfoot",
    ]
    for row in df.itertuples(index=False):
        neher = "--" if pd.isna(row.neher_site_state_rank) else str(int(row.neher_site_state_rank))
        wic = "--" if pd.isna(row.wic_filtered_site_state_rank) else str(int(row.wic_filtered_site_state_rank))
        lines.append(
            f"{int(row.site)} & {neher} & {wic} & {yes_no(row.in_neher2016_model)} & "
            f"{yes_no(row.in_harvey_pip95_model)} & {yes_no(row.in_shah2024_model)} & "
            f"{tex_escape(row.experimental_evidence_category)} & {tex_escape(row.evidence_note)} \\\\"
        )
    lines.extend([r"\end{longtable}", r"\endgroup"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_reusable_shap_tables() -> None:
    required_cols = [
        "site",
        "model_type",
        "covariate_name",
        "covariate_value",
        "shap_value",
        "n_distinct_test_ha1",
        "n_distinct_ref_contexts",
        "n_distinct_ref_ha1",
        "n_distinct_pairs",
        "n_folds",
        "fold_mean_shap",
        "fold_sd_shap",
        "meets_display_support",
    ]
    for src, dst in REUSABLE_SHAP_TABLES:
        if not src.exists():
            raise FileNotFoundError(f"Reusable SHAP table not found: {src}")
        table = pd.read_csv(src, sep="\t")
        missing = set(required_cols).difference(table.columns)
        if missing:
            raise ValueError(f"{src} is missing required Item 28 columns: {sorted(missing)}")
        table.to_csv(dst, sep="\t", index=False)


def export_additional_aggregate_tsvs() -> None:
    """Export all-position summaries (Item 40)."""
    for label, site_path, stab_path, ctrl_path, out_name in [
        (
            "neher_bedford",
            ROOT / "H3N2/output/H3N2_site_summary.tsv",
            ROOT / "H3N2/output/H3N2_site_stability.tsv",
            ROOT / "H3N2/output/H3N2_outcome_free_site_controls.tsv",
            "table_s_neher_bedford_all_sites.tsv",
        ),
        (
            "wic_strict",
            ROOT / "H3N2-WIC-no-egg-no-mixed-no-unknown/output/modeling/H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_site_summary.tsv",
            ROOT / "H3N2-WIC-no-egg-no-mixed-no-unknown/output/modeling/H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_site_stability.tsv",
            ROOT / "H3N2-WIC-no-egg-no-mixed-no-unknown/output/modeling/H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_outcome_free_site_controls.tsv",
            "table_s_wic_strict_all_sites.tsv",
        ),
    ]:
        if site_path.exists() and stab_path.exists():
            s_df = pd.read_csv(site_path, sep="\t")
            st_cols = [c for c in ["site", "mean_rank", "sd_rank", "median_rank", "iqr_rank", "top10_frequency", "top30_frequency"] if c in pd.read_csv(stab_path, sep="\t", nrows=1).columns]
            st_df = pd.read_csv(stab_path, sep="\t")[st_cols]
            merged = s_df.merge(st_df, on="site", how="left")
            if ctrl_path.exists():
                ctrl_df = pd.read_csv(ctrl_path, sep="\t")
                merged = merged.merge(ctrl_df, on="site", how="left")
            merged.to_csv(OUT_DIR / out_name, sep="\t", index=False)


def export_performance_tsvs(
    refit_dir: Path | None = None,
    sensitivity_folds: pd.DataFrame | None = None,
    secondary_refit_dir: Path | None = None,
) -> None:
    fold_parts = []
    for analysis in ANALYSES:
        fp = performance_path(analysis["cv_folds_path"], analysis["id"], refit_dir, secondary_refit_dir)
        is_refit = refit_dir is not None and analysis["id"] in PRIMARY_REFIT_SUBDIRS
        if is_refit or fp.exists():
            f_df = pd.read_csv(fp, sep=analysis["sep"])
            f_df.insert(0, "analysis", analysis["label"])
            if refit_dir is not None:
                if is_refit:
                    f_df["report_version"] = "primary_refit"
                elif secondary_refit_dir is not None:
                    f_df["report_version"] = "sensitivity_refit"
                else:
                    f_df["report_version"] = "previous_analysis"
            fold_parts.append(f_df)
    if sensitivity_folds is None:
        _, sensitivity_folds = refit_sensitivity_tables(refit_dir)
    if not sensitivity_folds.empty:
        fold_parts.append(sensitivity_folds)
    if secondary_refit_dir is not None:
        sec_folds_path = secondary_refit_dir / "sensitivities" / "remaining_11_sensitivities_folds.tsv"
        if not sec_folds_path.exists():
            raise FileNotFoundError(f"Missing secondary sensitivity fold table: {sec_folds_path}")
        sec_folds = pd.read_csv(sec_folds_path, sep="\t")
        if "report_version" not in sec_folds.columns:
            sec_folds["report_version"] = "sensitivity_refit"
        fold_parts.append(sec_folds)
    if fold_parts:
        combined = pd.concat(fold_parts, ignore_index=True)
        for col in ("best_iteration", "n_train"):
            if col in combined.columns:
                combined[col] = combined[col].astype("Int64")
        combined.to_csv(OUT_DIR / "table_s_cv_per_fold_performance.tsv", sep="\t", index=False)

    # Combined 95% HA1-cluster bootstrap contrasts
    boot_parts = []
    for analysis_id, collection_lbl, bpath in [
        ("nb", "Neher/Bedford", ROOT / "H3N2/output/H3N2_bootstrap_contrasts.tsv"),
        (
            "wic_strict", "WIC (strict CELL)",
            ROOT / "H3N2-WIC-no-egg-no-mixed-no-unknown/output/modeling/H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_bootstrap_contrasts.tsv",
        ),
        ("patristic", "Patristic sensitivity", OUT_DIR / "patristic_bootstrap_contrasts.tsv"),
    ]:
        bpath = performance_path(bpath, analysis_id, refit_dir, secondary_refit_dir)
        is_refit = refit_dir is not None and analysis_id in PRIMARY_REFIT_SUBDIRS
        if is_refit or bpath.exists():
            bdf = pd.read_csv(bpath, sep="\t")
            bdf.insert(0, "collection", collection_lbl)
            if refit_dir is not None:
                if is_refit:
                    bdf["report_version"] = "primary_refit"
                elif secondary_refit_dir is not None:
                    bdf["report_version"] = "sensitivity_refit"
                else:
                    bdf["report_version"] = "previous_analysis"
            boot_parts.append(bdf)
    if boot_parts:
        pd.concat(boot_parts, ignore_index=True).to_csv(
            OUT_DIR / "table_s_cluster_bootstrap_contrasts.tsv", sep="\t", index=False
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-refit-dir", type=Path,
                        help="Generate performance tables from archived primary summaries and available sensitivity predictions.")
    parser.add_argument("--secondary-refit-dir", type=Path,
                        help="Include refreshed secondary, patristic, unfiltered WIC, and remaining sensitivity summaries/folds.")
    parser.add_argument("--reference-counts", type=Path,
                        help="Update Table S3 eligibility from the reference-source counts by cohort and fold.")
    parser.add_argument("--benchmark-summary", type=Path,
                        help="Use refitted benchmark counts from JSON for Table S2. Alone, updates only Table S2.")
    parser.add_argument("--site-tables-only", action="store_true",
                        help="Regenerate Table S6 (.tsv/.tex) and all-position site summaries without altering S1-S5.")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.site_tables_only:
        table_s6 = build_table_s6()
        table_s6.to_csv(OUT_DIR / "table_s6_literature_overlap.tsv", sep="\t", index=False)
        export_additional_aggregate_tsvs()
        print(f"Generated Table S6 and all-position site summaries in {OUT_DIR}")
        return
    if args.benchmark_summary is not None or args.primary_refit_dir is None or args.secondary_refit_dir is not None:
        table_s2 = build_table_s2(args.benchmark_summary, args.secondary_refit_dir)
        table_s2.to_csv(OUT_DIR / "table_s2_reference_overlap.tsv", sep="\t", index=False)
        if args.benchmark_summary is not None and args.primary_refit_dir is None and args.reference_counts is None and args.secondary_refit_dir is None:
            return
    sensitivity_summary, sensitivity_folds = refit_sensitivity_tables(args.primary_refit_dir)
    table_s1 = build_table_s1(args.primary_refit_dir, sensitivity_summary, args.secondary_refit_dir)
    table_s1.to_csv(OUT_DIR / "table_s1_model_performance.tsv", sep="\t", index=False)
    export_performance_tsvs(args.primary_refit_dir, sensitivity_folds, args.secondary_refit_dir)
    if args.secondary_refit_dir is not None:
        sec_sens_path = args.secondary_refit_dir / "sensitivities" / "remaining_11_sensitivities_summary.tsv"
        if sec_sens_path.exists():
            sec_sens = pd.read_csv(sec_sens_path, sep="\t")
            comb_sens = pd.concat([sensitivity_summary, sec_sens], ignore_index=True).drop_duplicates(
                ["collection", "sensitivity", "model_type"], keep="first"
            )
            keep_cols = [
                c for c in [
                    "collection", "sensitivity", "model_type", "n_scorable_oof", "n_unscorable_oof",
                    "rmse_fold_mean", "rmse_fold_sd", "rmse_pooled_oof",
                    "spearman_fold_mean", "spearman_fold_sd", "spearman_pooled_oof", "notes", "report_version",
                ]
                if c in comb_sens.columns
            ]
            comb_sens[keep_cols].to_csv(OUT_DIR / "revision_sensitivities_summary.tsv", sep="\t", index=False)
    if args.reference_counts is not None or args.primary_refit_dir is None:
        table_s3 = build_table_s3(args.reference_counts)
        table_s3.to_csv(OUT_DIR / "table_s3_cohort_flow.tsv", sep="\t", index=False)
    if args.primary_refit_dir is not None:
        return
    table_s6 = build_table_s6()

    table_s6.to_csv(OUT_DIR / "table_s6_literature_overlap.tsv", sep="\t", index=False)

    copy_reusable_shap_tables()
    export_additional_aggregate_tsvs()
    print(f"Generated supplementary tables S1, S2, S3, S4, S5, S6 and aggregate TSVs in {OUT_DIR}")


if __name__ == "__main__":
    main()
