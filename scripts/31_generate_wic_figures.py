#!/usr/bin/env python3
"""Generate WIC analysis figures analogous to the original H3N2 LightGBM outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import seaborn as sns

from common import (
    append_qc_log,
    fit_additive_effects_multi,
    get_distance_feature_cols,
    get_prediction_color_feature,
    humanize_distance_label,
    load_config,
    make_wic_target_builder,
)
from paper_sites import NEHER2016_H3_SITE_ROWS, SHAH2024_H3_SITE_ROWS, WIC2023_H3_SITE_ROWS
from shap_reuse import save_signed_reusable_shap_figure


sns.set_theme(style="ticks", context="paper")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.size"] = 12
matplotlib.rcParams["axes.labelsize"] = 12
matplotlib.rcParams["xtick.labelsize"] = 12
matplotlib.rcParams["ytick.labelsize"] = 12
matplotlib.rcParams["legend.fontsize"] = 12
matplotlib.rcParams["legend.title_fontsize"] = 12
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False
matplotlib.rcParams["axes.linewidth"] = 0.8
matplotlib.rcParams["axes.edgecolor"] = "#333333"
matplotlib.rcParams["grid.color"] = "#d9d9d9"
matplotlib.rcParams["grid.linewidth"] = 0.6
matplotlib.rcParams["grid.alpha"] = 0.8
MONO_FONT = "DejaVu Sans Mono"
KOEL_SITES = {145, 155, 156, 158, 159, 189, 193}
NEHER_SITES = {int(row["site"]) for row in NEHER2016_H3_SITE_ROWS}
HARVEY_SITES = {int(row["site"]) for row in WIC2023_H3_SITE_ROWS}
SHAH_SITES = {int(row["site"]) for row in SHAH2024_H3_SITE_ROWS}
TOP30_TEXT_SIZE = 16
STACKED_NOTE_SIZE = 14
DIAGNOSTIC_POINT_SIZE = 14
NEHER_ANALOG_POINT_SIZE = 18
RESIDUAL_POINT_SIZE = 20
# Okabe-Ito colorblind-accessible discrete palette matching Fig. 1 / scripts/08 (Item 32)
COMPONENT_PALETTE = {
    "mean_abs_shap_change": ("#0072B2", "Mismatch"),
    "mean_abs_shap_virus_aa": ("#E69F00", "Test-virus residue"),
    "mean_abs_shap_serum_aa": ("#009E73", "Reference-virus residue"),
}


def get_observed_titer_col(df: pd.DataFrame) -> str:
    if "observed_standardized_titer" in df.columns:
        return "observed_standardized_titer"
    return "standardized_titer"


def filter_scorable(df: pd.DataFrame) -> pd.DataFrame:
    if "is_scorable" in df.columns:
        return df[df["is_scorable"].astype(bool)].copy()
    return df.copy()


def finish_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.set_facecolor("white")
    if grid_axis is None:
        ax.grid(False)
    else:
        ax.grid(axis=grid_axis, color="#d9d9d9", linewidth=0.6)
        other_axis = "x" if grid_axis == "y" else "y"
        ax.grid(axis=other_axis, visible=False)
    sns.despine(ax=ax)


def maybe_set_component_ticks(ax: plt.Axes, step: float) -> None:
    xmax = ax.get_xlim()[1]
    if xmax > 0:
        ax.xaxis.set_major_locator(MultipleLocator(step))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="H3N2-WIC/config/wic_ha1_model.json")
    return parser.parse_args()


def build_reciprocal_pairs(df: pd.DataFrame) -> pd.DataFrame:
    left = df[
        [
            "virusStrain",
            "serumStrain",
            "standardized_titer",
            "context_corrected_titer",
        ]
    ].copy()
    left = left.rename(
        columns={
            "virusStrain": "virus_a",
            "serumStrain": "virus_b",
            "standardized_titer": "standardized_ab",
            "context_corrected_titer": "corrected_ab",
        }
    )
    right = left.rename(
        columns={
            "virus_a": "virus_b",
            "virus_b": "virus_a",
            "standardized_ab": "standardized_ba",
            "corrected_ab": "corrected_ba",
        }
    )
    merged = left.merge(right, on=["virus_a", "virus_b"], how="inner")
    merged = merged[merged["virus_a"] < merged["virus_b"]].copy()
    return merged


def humanize_feature_label(feature: str) -> str:
    if feature.startswith("change_"):
        site = feature.split("_")[1]
        return f"{site.rjust(3)} "
    if feature.startswith("sub_"):
        _, site, serum_aa, virus_aa = feature.split("_", 3)
        return f"{site.rjust(3)} {serum_aa}->{virus_aa}"
    if re.fullmatch(r"[A-Z]\d+", feature):
        aa = feature[0]
        site = feature[1:]
        return f"{aa}{site.rjust(3)} "
    if re.fullmatch(r"\d+[A-Z]", feature):
        site = feature[:-1]
        aa = feature[-1]
        return f"{site.rjust(3)}{aa}"
    mapping = {
        "temporal_distance": "temporal distance ",
        "patristic_distance": "patristic distance ",
        "virus_passage_class": "virus passage ",
        "reference_passage_class": "serum passage ",
        "virus_passage_known": "virus passage known ",
        "reference_passage_known": "serum passage known ",
        "antiserum_class": "antiserum class ",
        "rbc_type": "rbc type ",
        "rbc_species": "rbc species ",
        "oseltamivir_present": "oseltamivir present ",
        "oseltamivir_nm": "oseltamivir nm ",
    }
    return mapping.get(feature, feature.replace("_", " ").lower() + " ")


def humanize_model_label(model_type: str, has_patristic: bool = False) -> str:
    ctx_suffix = "+ context + patristic" if has_patristic else "+ context"
    mapping = {
        "additive_only": "context additive only",
        "context_only": "context + patristic only" if has_patristic else "context only",
        "ha1_distance_context": f"HA1 distance {ctx_suffix}",
        "ridge_site_state_context": f"ridge site-state {ctx_suffix}",
        "randomized_binary_context": f"shuffled site changes {ctx_suffix}",
        "shuffled_outcome_context": f"shuffled outcome {ctx_suffix}",
        "binary_site_context": f"site mismatch {ctx_suffix}",
        "site_state_context": f"site-state {ctx_suffix}",
        "substitution_identity_context": f"substitution {ctx_suffix}",
    }
    return mapping.get(model_type, model_type.replace("_", " "))


def humanize_split_label(split_type: str) -> str:
    mapping = {
        "random_10pct_measurements": "random 10% measurements",
        "grouped_10pct_viruses": "all measurements for 10% HA1s",
    }
    return mapping.get(split_type, split_type.replace("_", " "))


def humanize_homologous_source(label: str) -> str:
    mapping = {
        "homologous": "measured homologous",
        "max_observed": "max observed fallback",
    }
    return mapping.get(label, label.replace("_", " "))


def strict_wic_descriptive_titers(titers: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Use the full cohort for Fig. S8 and estimate the context offsets on eligible assays."""
    standardize = make_wic_target_builder(
        homologous_agg=cfg.get("homologous_agg", "max"),
        homologous_fallback=cfg.get("homologous_fallback", "max_observed"),
        reference_rule="uncensored",
    )
    standardized, _, _, _, sources, _ = standardize(titers, titers.iloc[:0])
    eligible = sources != "unscorable"
    factors = ["serumSequenceId", "assay_date_label", "antiserum_class", "rbc_type"]
    plot = titers.loc[eligible, factors].copy()
    plot["homologous_titer_source"] = sources[eligible]
    plot["standardized_titer"] = standardized[eligible]
    offsets = fit_additive_effects_multi(plot, "standardized_titer", factors)
    plot["context_corrected_titer"] = offsets["residual"]
    return plot


def save_residualization_diagnostic(titers: pd.DataFrame, cfg: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    if cfg["subtype"] == "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN":
        plot = strict_wic_descriptive_titers(titers, cfg)
        for source, label, color, marker in [
            ("homologous", "Uncensored homologous", "#0072B2", "o"),
            ("max_observed", "Uncensored proxy", "#D55E00", "D"),
        ]:
            rows = plot.loc[plot["homologous_titer_source"] == source]
            proxy = source == "max_observed"
            ax.scatter(
                rows["standardized_titer"], rows["context_corrected_titer"],
                label=f"{label} ({len(rows):,})", color=color, marker=marker,
                s=42 if proxy else RESIDUAL_POINT_SIZE, alpha=1 if proxy else 0.35,
                edgecolors="white" if proxy else "none", linewidths=0.6, rasterized=True,
            )
        legend_title = "Full-cohort standardization"
        ax.set_xlabel(r"Standardized titer reduction ($\log_2$ units)")
        ax.set_ylabel(r"Context-adjusted residual ($\log_2$ units)")
    else:
        sns.scatterplot(
            data=titers,
            x="standardized_titer",
            y="context_corrected_titer",
            hue=titers["homologous_titer_source"].map(humanize_homologous_source),
            alpha=0.55,
            s=RESIDUAL_POINT_SIZE,
            linewidth=0,
            rasterized=True,
            ax=ax,
        )
        legend_title = "Homologous reference source"
        ax.set_xlabel(r"Standardized titer ($\log_2$)")
        ax.set_ylabel(r"Context-residualized titer ($\log_2$)")
    legend = ax.legend(title=legend_title, frameon=True, framealpha=1.0)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#444444")
    finish_axes(ax=ax, grid_axis=None)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def site_flag_suffix(row: pd.Series) -> str:
    flags = []
    if bool(row.get("in_koel", False)):
        flags.append("K")
    if bool(row.get("in_neher2016", row.get("named_in_neher2016", False))):
        flags.append("NB")
    if bool(row.get("in_harvey2023", row.get("named_in_wic2023", False))):
        flags.append("HW")
    if bool(row.get("in_shah2024", row.get("named_in_shah2024", False))):
        flags.append("SW")
    return f" [{', '.join(flags)}]" if flags else ""


def add_reference_flags(df: pd.DataFrame) -> pd.DataFrame:
    merged = df.copy()
    merged["in_koel"] = merged["site"].astype(int).isin(KOEL_SITES)
    merged["in_neher2016"] = merged["site"].astype(int).isin(NEHER_SITES)
    merged["in_harvey2023"] = merged["site"].astype(int).isin(HARVEY_SITES)
    merged["in_shah2024"] = merged["site"].astype(int).isin(SHAH_SITES)
    return merged


def read_optional_table(path: str, sep: str = ",") -> pd.DataFrame | None:
    if not Path(path).exists():
        return None
    try:
        return pd.read_csv(path, sep=sep)
    except pd.errors.EmptyDataError:
        return None


def reference_bar_color(row: pd.Series) -> str:
    neher = bool(row.get("named_in_neher2016", row.get("in_neher2016", False)))
    harvey = bool(row.get("named_in_wic2023", row.get("in_harvey2023", False)))
    shah = bool(row.get("named_in_shah2024", row.get("in_shah2024", False)))
    if neher and harvey and shah:
        return "#7f2704"
    if neher and harvey:
        return "#a50f15"
    if neher and shah:
        return "#7f3b08"
    if harvey and shah:
        return "#238b45"
    if neher:
        return "#ef6548"
    if harvey:
        return "#3182bd"
    if shah:
        return "#31a354"
    return "#bdbdbd"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    figures_dir = cfg["figures_dir"]
    color_col = get_prediction_color_feature(cfg)
    has_patristic = "patristic_distance" in get_distance_feature_cols(cfg)
    feature_summary = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_feature_shap_importance.csv")
    reusable_shap = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_reusable_shap_values.tsv", sep="\t")
    site_summary = add_reference_flags(pd.read_csv(f"{cfg['output_dir']}/{cfg['subtype']}_site_summary.tsv", sep="\t"))
    site_importance = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_site_importance.csv")
    site_importance = add_reference_flags(site_importance) if site_importance is not None else site_summary.copy()
    site_stability = add_reference_flags(pd.read_csv(f"{cfg['output_dir']}/{cfg['subtype']}_site_stability.tsv", sep="\t"))
    substitution_feature_summary = read_optional_table(
        f"{cfg['output_dir']}/{cfg['subtype']}_substitution_feature_shap_importance.csv"
    )
    substitution_site_summary = add_reference_flags(
        pd.read_csv(f"{cfg['output_dir']}/{cfg['subtype']}_substitution_site_summary.tsv", sep="\t")
    )
    substitution_site_importance = read_optional_table(
        f"{cfg['output_dir']}/{cfg['subtype']}_substitution_site_importance.csv"
    )
    substitution_site_importance = (
        add_reference_flags(substitution_site_importance)
        if substitution_site_importance is not None
        else substitution_site_summary.copy()
    )
    substitution_site_stability = add_reference_flags(
        pd.read_csv(f"{cfg['output_dir']}/{cfg['subtype']}_substitution_site_stability.tsv", sep="\t")
    )
    cv_results = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_cv_results.tsv", sep="\t")
    oof = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_oof_predictions.tsv", sep="\t")
    titers = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_matched_titers.tsv", sep="\t")
    neher_pred = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_neher_analog_predictions.tsv", sep="\t")
    neher_metrics = read_optional_table(f"{cfg['output_dir']}/{cfg['subtype']}_neher_analog_metrics.tsv", sep="\t")
    lines = []

    if cv_results is not None:
        cv_results["model_label"] = cv_results["model_type"].map(
            lambda m: humanize_model_label(str(m), has_patristic=has_patristic)
        )
    if neher_metrics is not None:
        neher_metrics["model_label"] = neher_metrics["model_type"].map(
            lambda m: humanize_model_label(str(m), has_patristic=has_patristic)
        )
        neher_metrics["split_label"] = neher_metrics["split_type"].map(humanize_split_label)
    cmap = plt.get_cmap("coolwarm")
    if feature_summary is not None:
        top_feature_summary = feature_summary.head(30).iloc[::-1].copy()
        top_feature_summary["label"] = top_feature_summary["feature"].map(humanize_feature_label)
        vmax = float(np.max(np.abs(top_feature_summary["mean_signed_shap"]))) or 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        colors = [cmap(norm(v)) for v in top_feature_summary["mean_signed_shap"]]

        fig, ax = plt.subplots(figsize=(11, 10))
        ax.barh(top_feature_summary["label"], top_feature_summary["mean_abs_shap"], color=colors)
        ax.set_xlabel("mean |SHAP|")
        ax.set_ylabel("")
        ax.xaxis.label.set_fontfamily(MONO_FONT)
        for tick in ax.get_yticklabels():
            tick.set_fontfamily(MONO_FONT)
        for tick in ax.get_xticklabels():
            tick.set_fontfamily(MONO_FONT)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, pad=0.02)
        cb.set_label("mean signed SHAP")
        cb.ax.yaxis.label.set_fontfamily(MONO_FONT)
        for tick in cb.ax.get_yticklabels():
            tick.set_fontfamily(MONO_FONT)
        finish_axes(ax=ax, grid_axis="x")
        fig.tight_layout()
        shap_summary_path = f"{figures_dir}/{cfg['subtype']}_shap_summary_top30.pdf"
        fig.savefig(shap_summary_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved SHAP summary figure: {shap_summary_path}")
    else:
        lines.append("Skipped SHAP summary figure: missing feature_shap_importance.csv")

    site_colors = [reference_bar_color(row) for _, row in site_importance.iterrows()]
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.bar(site_importance["site"], site_importance["mean_abs_shap"], color=site_colors, width=1.0)
    ax.set_xlabel("Mature HA1 position")
    ax.set_ylabel(r"Mean |SHAP| ($\log_2$ residual titer)")
    finish_axes(ax=ax, grid_axis="y")
    fig.tight_layout()
    site_bar_path = f"{figures_dir}/{cfg['subtype']}_site_importance_bar.pdf"
    fig.savefig(site_bar_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines.append(f"Saved site importance figure: {site_bar_path}")

    top_sites = site_summary.nsmallest(30, "rank").sort_values("rank", ascending=False).copy()
    component_cols = [
        "mean_abs_shap_change",
        "mean_abs_shap_virus_aa",
        "mean_abs_shap_serum_aa",
    ]

    fig, ax = plt.subplots(figsize=(13.2, 10.8))
    y = np.arange(len(top_sites))
    left = np.zeros(len(top_sites), dtype=float)
    for abs_col in component_cols:
        color, label = COMPONENT_PALETTE[abs_col]
        widths = top_sites[abs_col].to_numpy(dtype=float)
        ax.barh(y, widths, left=left, color=color, edgecolor="white", linewidth=0.6, label=label)
        left += widths
    ax.set_yticks(y)
    ax.set_yticklabels([f"{int(row['site'])}{site_flag_suffix(row)}" for _, row in top_sites.iterrows()])
    ax.set_xlabel(r"Mean |SHAP| ($\log_2$ residual titer)")
    ax.set_ylabel("Mature HA1 position")
    ax.xaxis.label.set_fontsize(TOP30_TEXT_SIZE)
    ax.yaxis.label.set_fontsize(TOP30_TEXT_SIZE)
    ax.tick_params(axis="both", labelsize=TOP30_TEXT_SIZE)
    legend = ax.legend(
        title="Site-state component",
        loc="lower right",
        frameon=True,
        framealpha=1.0,
        fontsize=STACKED_NOTE_SIZE,
        title_fontsize=STACKED_NOTE_SIZE,
    )
    if legend is not None:
        legend.get_frame().set_facecolor("white")
        legend.get_frame().set_edgecolor("#444444")
    maybe_set_component_ticks(ax, 0.05)
    finish_axes(ax=ax, grid_axis="x")
    fig.tight_layout()
    site_component_path = f"{figures_dir}/{cfg['subtype']}_site_component_top30.pdf"
    fig.savefig(site_component_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines.append(f"Saved site component figure: {site_component_path}")

    stability_top = site_stability.nsmallest(30, "rank").sort_values("mean_rank", ascending=True).copy()
    freq_norm = plt.Normalize(0.0, 1.0)
    freq_cmap = plt.get_cmap("viridis")
    point_colors = [freq_cmap(freq_norm(v)) for v in stability_top["top30_frequency"].to_numpy(dtype=float)]
    fig, ax = plt.subplots(figsize=(11.3, 10.3))
    y = np.arange(len(stability_top))
    ax.hlines(
        y=y,
        xmin=stability_top["mean_rank"] - stability_top["sd_rank"],
        xmax=stability_top["mean_rank"] + stability_top["sd_rank"],
        color="#9e9e9e",
        linewidth=2,
    )
    ax.scatter(
        stability_top["mean_rank"],
        y,
        c=point_colors,
        s=55,
        edgecolors="black",
        linewidths=0.4,
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([f"{int(row['site'])}{site_flag_suffix(row)}" for _, row in stability_top.iterrows()])
    ax.set_xlabel("mean fold rank ± SD")
    ax.set_ylabel("Mature HA1 position")
    ax.invert_yaxis()
    freq_sm = plt.cm.ScalarMappable(cmap=freq_cmap, norm=freq_norm)
    freq_sm.set_array([])
    cb = fig.colorbar(freq_sm, ax=ax, pad=0.02)
    cb.set_label("top 30 frequency")
    finish_axes(ax=ax, grid_axis="x")
    fig.tight_layout()
    stability_path = f"{figures_dir}/{cfg['subtype']}_site_stability_top30.pdf"
    fig.savefig(stability_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines.append(f"Saved site stability figure: {stability_path}")

    if oof is not None:
        oof_sc = filter_scorable(oof)
        obs_col = get_observed_titer_col(oof_sc)
        oof_sc = oof_sc.dropna(subset=[obs_col, "predicted_standardized_titer_site_state"])
        fig, ax = plt.subplots(figsize=(8.8, 6.8))
        scatter = ax.scatter(
            oof_sc[obs_col],
            oof_sc["predicted_standardized_titer_site_state"],
            c=oof_sc[color_col],
            cmap="viridis",
            s=DIAGNOSTIC_POINT_SIZE,
            alpha=0.55,
            linewidths=0,
            rasterized=True,
        )
        lo = float(np.nanmin([oof_sc[obs_col].min(), oof_sc["predicted_standardized_titer_site_state"].min()]))
        hi = float(np.nanmax([oof_sc[obs_col].max(), oof_sc["predicted_standardized_titer_site_state"].max()]))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(r"Observed standardized titer ($\log_2$)")
        ax.set_ylabel(r"Predicted standardized titer ($\log_2$)")
        cb = fig.colorbar(scatter, ax=ax, pad=0.02)
        cb.set_label(humanize_distance_label(color_col))
        finish_axes(ax=ax, grid_axis=None)
        fig.tight_layout()
        scatter_path = f"{figures_dir}/{cfg['subtype']}_predicted_vs_actual.pdf"
        fig.savefig(scatter_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved predicted-vs-actual figure: {scatter_path}")
    else:
        lines.append("Skipped predicted-vs-actual figure: missing oof_predictions.tsv")

    if substitution_feature_summary is not None:
        sub_top_feature_summary = substitution_feature_summary.head(30).iloc[::-1].copy()
        sub_top_feature_summary["label"] = sub_top_feature_summary["feature"].map(humanize_feature_label)
        sub_vmax = float(np.max(np.abs(sub_top_feature_summary["mean_signed_shap"]))) or 1.0
        sub_norm = TwoSlopeNorm(vmin=-sub_vmax, vcenter=0.0, vmax=sub_vmax)
        sub_colors = [cmap(sub_norm(v)) for v in sub_top_feature_summary["mean_signed_shap"]]

        fig, ax = plt.subplots(figsize=(11, 10))
        ax.barh(sub_top_feature_summary["label"], sub_top_feature_summary["mean_abs_shap"], color=sub_colors)
        ax.set_xlabel("mean |SHAP|")
        ax.set_ylabel("")
        ax.xaxis.label.set_fontfamily(MONO_FONT)
        for tick in ax.get_yticklabels():
            tick.set_fontfamily(MONO_FONT)
        for tick in ax.get_xticklabels():
            tick.set_fontfamily(MONO_FONT)
        sub_sm = plt.cm.ScalarMappable(cmap=cmap, norm=sub_norm)
        sub_sm.set_array([])
        cb = fig.colorbar(sub_sm, ax=ax, pad=0.02)
        cb.set_label("mean signed SHAP")
        cb.ax.yaxis.label.set_fontfamily(MONO_FONT)
        for tick in cb.ax.get_yticklabels():
            tick.set_fontfamily(MONO_FONT)
        finish_axes(ax=ax, grid_axis="x")
        fig.tight_layout()
        sub_shap_summary_path = f"{figures_dir}/{cfg['subtype']}_substitution_shap_summary_top30.pdf"
        fig.savefig(sub_shap_summary_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved substitution SHAP summary figure: {sub_shap_summary_path}")
    else:
        lines.append("Skipped substitution SHAP summary figure: missing substitution_feature_shap_importance.csv")

    if reusable_shap is not None:
        signed_shap_path = f"{figures_dir}/{cfg['subtype']}_signed_feature_shap_top20.pdf"
        save_signed_reusable_shap_figure(reusable_shap=reusable_shap, out_path=signed_shap_path)
        lines.append(f"Saved signed feature SHAP figure: {signed_shap_path}")
    else:
        lines.append("Skipped signed feature SHAP figure: missing reusable_shap_values.tsv")

    sub_site_colors = [reference_bar_color(row) for _, row in substitution_site_importance.iterrows()]
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.bar(
        substitution_site_importance["site"],
        substitution_site_importance["mean_abs_shap"],
        color=sub_site_colors,
        width=1.0,
    )
    ax.set_xlabel("Mature HA1 position")
    ax.set_ylabel(r"Mean |SHAP| ($\log_2$ residual titer)")
    finish_axes(ax=ax, grid_axis="y")
    fig.tight_layout()
    sub_site_bar_path = f"{figures_dir}/{cfg['subtype']}_substitution_site_importance_bar.pdf"
    fig.savefig(sub_site_bar_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines.append(f"Saved substitution site importance figure: {sub_site_bar_path}")

    sub_top_sites = substitution_site_summary.nsmallest(30, "rank").sort_values("rank", ascending=False).copy()
    sub_site_vmax = float(np.max(np.abs(sub_top_sites["mean_signed_shap"]))) or 1.0
    sub_site_norm = TwoSlopeNorm(vmin=-sub_site_vmax, vcenter=0.0, vmax=sub_site_vmax)
    sub_bar_colors = [cmap(sub_site_norm(v)) for v in sub_top_sites["mean_signed_shap"]]
    sub_labels = []
    for _, row in sub_top_sites.iterrows():
        suffix = site_flag_suffix(row)
        top_terms = row["top_substitution_terms"] if isinstance(row["top_substitution_terms"], str) else ""
        label = f"{int(row['site'])}{suffix}"
        if top_terms:
            label = f"{label} | {top_terms}"
        sub_labels.append(label)
    fig, ax = plt.subplots(figsize=(15.2, 10.2))
    ax.barh(sub_labels, sub_top_sites["mean_abs_shap"], color=sub_bar_colors)
    ax.set_xlabel("mean |SHAP|")
    ax.set_ylabel("site")
    ax.xaxis.label.set_fontsize(TOP30_TEXT_SIZE)
    ax.yaxis.label.set_fontsize(TOP30_TEXT_SIZE)
    ax.tick_params(axis="both", labelsize=TOP30_TEXT_SIZE)
    sub_site_sm = plt.cm.ScalarMappable(cmap=cmap, norm=sub_site_norm)
    sub_site_sm.set_array([])
    cb = fig.colorbar(sub_site_sm, ax=ax, pad=0.02)
    cb.set_label("mean signed SHAP")
    cb.ax.yaxis.label.set_size(TOP30_TEXT_SIZE)
    cb.ax.tick_params(labelsize=TOP30_TEXT_SIZE)
    maybe_set_component_ticks(ax, 0.05)
    finish_axes(ax=ax, grid_axis="x")
    fig.tight_layout()
    sub_site_component_path = f"{figures_dir}/{cfg['subtype']}_substitution_site_component_top30.pdf"
    fig.savefig(sub_site_component_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines.append(f"Saved substitution site summary figure: {sub_site_component_path}")

    sub_stability_top = substitution_site_stability.nsmallest(30, "rank").sort_values("mean_rank", ascending=True).copy()
    point_colors = [freq_cmap(freq_norm(v)) for v in sub_stability_top["top30_frequency"].to_numpy(dtype=float)]
    fig, ax = plt.subplots(figsize=(11.3, 10.2))
    y = np.arange(len(sub_stability_top))
    ax.hlines(
        y=y,
        xmin=sub_stability_top["mean_rank"] - sub_stability_top["sd_rank"],
        xmax=sub_stability_top["mean_rank"] + sub_stability_top["sd_rank"],
        color="#9e9e9e",
        linewidth=2,
    )
    ax.scatter(
        sub_stability_top["mean_rank"],
        y,
        c=point_colors,
        s=55,
        edgecolors="black",
        linewidths=0.4,
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([f"{int(row['site'])}{site_flag_suffix(row)}" for _, row in sub_stability_top.iterrows()])
    ax.set_xlabel("mean fold rank ± SD")
    ax.set_ylabel("Mature HA1 position")
    ax.invert_yaxis()
    sub_freq_sm = plt.cm.ScalarMappable(cmap=freq_cmap, norm=freq_norm)
    sub_freq_sm.set_array([])
    cb = fig.colorbar(sub_freq_sm, ax=ax, pad=0.02)
    cb.set_label("top 30 frequency")
    finish_axes(ax=ax, grid_axis="x")
    fig.tight_layout()
    sub_stability_path = f"{figures_dir}/{cfg['subtype']}_substitution_site_stability_top30.pdf"
    fig.savefig(sub_stability_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines.append(f"Saved substitution site stability figure: {sub_stability_path}")

    if oof is not None:
        oof_sc = filter_scorable(oof)
        obs_col = get_observed_titer_col(oof_sc)
        oof_sc = oof_sc.dropna(subset=[obs_col, "predicted_standardized_titer_substitution"])
        fig, ax = plt.subplots(figsize=(8.8, 6.8))
        scatter = ax.scatter(
            oof_sc[obs_col],
            oof_sc["predicted_standardized_titer_substitution"],
            c=oof_sc[color_col],
            cmap="viridis",
            s=DIAGNOSTIC_POINT_SIZE,
            alpha=0.55,
            linewidths=0,
            rasterized=True,
        )
        lo = float(np.nanmin([oof_sc[obs_col].min(), oof_sc["predicted_standardized_titer_substitution"].min()]))
        hi = float(np.nanmax([oof_sc[obs_col].max(), oof_sc["predicted_standardized_titer_substitution"].max()]))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(r"Observed standardized titer ($\log_2$)")
        ax.set_ylabel(r"Predicted standardized titer ($\log_2$)")
        cb = fig.colorbar(scatter, ax=ax, pad=0.02)
        cb.set_label(humanize_distance_label(color_col))
        finish_axes(ax=ax, grid_axis=None)
        fig.tight_layout()
        sub_scatter_path = f"{figures_dir}/{cfg['subtype']}_substitution_predicted_vs_actual.pdf"
        fig.savefig(sub_scatter_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved substitution predicted-vs-actual figure: {sub_scatter_path}")
    else:
        lines.append("Skipped substitution predicted-vs-actual figure: missing oof_predictions.tsv")

    if cv_results is not None:
        desired = [
            "additive_only",
            "context_only",
            "ha1_distance_context",
            "ridge_site_state_context",
            "randomized_binary_context",
            "shuffled_outcome_context",
            "binary_site_context",
            "site_state_context",
            "substitution_identity_context",
        ]
        present = [m for m in desired if m in set(cv_results["model_type"].astype(str))]
        fig, ax = plt.subplots(figsize=(5.6, 7.6))
        cv_plot = cv_results[cv_results["model_type"].isin(present)].copy()
        model_order = [humanize_model_label(m, has_patristic=has_patristic) for m in present]
        sns.boxplot(
            data=cv_plot,
            x="model_label",
            y="rmse",
            order=model_order,
            color="#9ecae1",
            width=0.55,
            showfliers=False,
            linewidth=0.9,
            ax=ax,
        )
        plt.setp(ax.get_xticklabels(), rotation=90, ha="center", va="top")
        ax.set_ylabel(r"Held-out RMSE ($\log_2$ titer)")
        ax.set_xlabel("")
        finish_axes(ax=ax, grid_axis="y")
        fig.tight_layout()
        cv_fig_path = f"{figures_dir}/{cfg['subtype']}_cv_performance_summary.pdf"
        fig.savefig(cv_fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved CV summary figure: {cv_fig_path}")
    else:
        lines.append("Skipped CV summary figure: missing cv_results.tsv")

    if titers is not None:
        diag_path = Path(figures_dir) / f"{cfg['subtype']}_residualization_diagnostic.pdf"
        save_residualization_diagnostic(titers, cfg, diag_path)
        lines.append(f"Saved residualization diagnostic figure: {diag_path}")

        reciprocal = build_reciprocal_pairs(titers)
        fig, ax = plt.subplots(figsize=(6.8, 6.8))
        ax.scatter(
            reciprocal["standardized_ab"],
            reciprocal["standardized_ba"],
            s=DIAGNOSTIC_POINT_SIZE,
            alpha=0.45,
            color="#756bb1",
            linewidths=0,
            rasterized=True,
        )
        lo = min(reciprocal["standardized_ab"].min(), reciprocal["standardized_ba"].min())
        hi = max(reciprocal["standardized_ab"].max(), reciprocal["standardized_ba"].max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1)
        ax.set_xlabel(r"Standardized titer A vs B ($\log_2$)")
        ax.set_ylabel(r"Standardized titer B vs A ($\log_2$)")
        finish_axes(ax=ax, grid_axis=None)
        fig.tight_layout()
        reciprocal_path = f"{figures_dir}/{cfg['subtype']}_reciprocal_symmetry.pdf"
        fig.savefig(reciprocal_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved reciprocal symmetry figure: {reciprocal_path}")
    else:
        lines.append("Skipped residualization diagnostic figure: missing matched_titers.tsv")
        lines.append("Skipped reciprocal symmetry figure: missing matched_titers.tsv")

    if neher_pred is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8), sharex=True, sharey=True)
        panel_map = [
            ("random_10pct_measurements", "A. Random 10% measurements"),
            ("grouped_10pct_viruses", "B. Held-out 10% HA1 sequences"),
        ]
        obs_col = get_observed_titer_col(neher_pred)
        for ax, (split_name, panel_title) in zip(axes, panel_map):
            sub = filter_scorable(neher_pred[neher_pred["split_type"] == split_name])
            sub = sub.dropna(subset=[obs_col, "predicted_standardized_titer_site_state"])
            ax.scatter(
                sub[obs_col],
                sub["predicted_standardized_titer_site_state"],
                s=NEHER_ANALOG_POINT_SIZE,
                alpha=0.55,
                color="#0072B2",
                edgecolors="none",
                rasterized=True,
            )
            lo = min(sub[obs_col].min(), sub["predicted_standardized_titer_site_state"].min())
            hi = max(sub[obs_col].max(), sub["predicted_standardized_titer_site_state"].max())
            ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1)
            ax.set_title(panel_title, loc="left", fontweight="bold", fontsize=13)
            ax.set_xlabel(r"Observed standardized titer ($\log_2$)")
            finish_axes(ax=ax, grid_axis=None)
        axes[0].set_ylabel(r"Predicted standardized titer ($\log_2$)")
        fig.tight_layout()
        neher_fig_path = f"{figures_dir}/{cfg['subtype']}_neher2016_fig2_analog.pdf"
        fig.savefig(neher_fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved Neher 2016 analog figure: {neher_fig_path}")
    else:
        lines.append("Skipped Neher 2016 analog figure: missing neher_analog_predictions.tsv")

    if neher_metrics is not None:
        candidate_models = [
            ("additive_only", "#999999"),
            ("context_only", "#E69F00"),
            ("ridge_site_state_context", "#CC79A7"),
            ("binary_site_context", "#56B4E9"),
            ("site_state_context", "#0072B2"),
            ("substitution_identity_context", "#D55E00"),
        ]
        present_types = set(neher_metrics["model_type"].astype(str))
        selected = [(m, c) for m, c in candidate_models if m in present_types]
        fig, ax = plt.subplots(figsize=(10.8, 5.4))
        heldout_plot = neher_metrics[neher_metrics["model_type"].isin([m for m, _ in selected])].copy()
        hue_order = [humanize_model_label(m, has_patristic=has_patristic) for m, _ in selected]
        palette = [c for _, c in selected]
        split_order = ["random 10% measurements", "all measurements for 10% HA1s"]
        sns.barplot(
            data=heldout_plot,
            x="split_label",
            y="rmse",
            hue="model_label",
            hue_order=hue_order,
            order=split_order,
            palette=palette,
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel(r"Held-out RMSE ($\log_2$ titer)")
        legend = ax.legend(
            title="Model",
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            frameon=True,
            framealpha=1.0,
        )
        if legend is not None:
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_edgecolor("#444444")
        finish_axes(ax=ax, grid_axis="y")
        fig.tight_layout()
        heldout_compare_path = f"{figures_dir}/{cfg['subtype']}_heldout_model_comparison.pdf"
        fig.savefig(heldout_compare_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Saved held-out comparison figure: {heldout_compare_path}")
    else:
        lines.append("Skipped held-out comparison figure: missing neher_analog_metrics.tsv")

    append_qc_log(cfg, "31_generate_wic_figures", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
