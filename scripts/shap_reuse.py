"""Utilities for exporting value-specific SHAP summaries with context support and clear labels (Items 28, 33)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict

import numpy as np
import pandas as pd

MIN_DISPLAY_REF_CONTEXTS = 5
MIN_DISPLAY_TEST_HA1 = 10
MIN_DISPLAY_FOLDS = 3


@dataclass
class ReuseEntry:
    value_sum: float = 0.0
    count: int = 0
    test_ha1s: set[str] = field(default_factory=set)
    ref_contexts: set[str] = field(default_factory=set)
    ref_ha1s: set[str] = field(default_factory=set)
    pairs: set[tuple[str, str]] = field(default_factory=set)
    fold_sums: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    fold_counts: dict[int, int] = field(default_factory=lambda: defaultdict(int))


ReuseStats = DefaultDict[tuple[int, str, str], ReuseEntry]


def new_reuse_stats() -> ReuseStats:
    return defaultdict(ReuseEntry)


def merge_reuse_stats(target: ReuseStats, source: ReuseStats) -> None:
    for key, src in source.items():
        dst = target[key]
        dst.value_sum += src.value_sum
        dst.count += src.count
        dst.test_ha1s.update(src.test_ha1s)
        dst.ref_contexts.update(src.ref_contexts)
        dst.ref_ha1s.update(src.ref_ha1s)
        dst.pairs.update(src.pairs)
        for fold, fsum in src.fold_sums.items():
            dst.fold_sums[fold] += fsum
        for fold, fcnt in src.fold_counts.items():
            dst.fold_counts[fold] += fcnt


def _add_stat(
    stats: ReuseStats,
    key: tuple[int, str, str],
    shap_values: pd.Series,
    mask: pd.Series,
    meta_df: pd.DataFrame | None = None,
    test_ha1_col: str = "virus_ha1_sequence",
    ref_context_col: str = "serumIsolate",
    ref_ha1_col: str = "serum_ha1_sequence",
    fold_col: str = "fold",
) -> None:
    sel_vals = pd.to_numeric(shap_values.loc[mask], errors="coerce")
    valid_idx = sel_vals.dropna().index
    if len(valid_idx) == 0:
        return
    vals = sel_vals.loc[valid_idx]
    entry = stats[key]
    entry.value_sum += float(vals.sum())
    entry.count += int(len(vals))

    if meta_df is not None:
        sub_meta = meta_df.loc[valid_idx]
        has_t = test_ha1_col in sub_meta.columns
        has_r = ref_context_col in sub_meta.columns
        has_rh = ref_ha1_col in sub_meta.columns
        if has_t:
            t_vals = sub_meta[test_ha1_col].astype(str)
            entry.test_ha1s.update(t_vals.tolist())
        if has_r:
            r_vals = sub_meta[ref_context_col].astype(str)
            entry.ref_contexts.update(r_vals.tolist())
        if has_rh:
            entry.ref_ha1s.update(sub_meta[ref_ha1_col].astype(str).tolist())
        if has_t and has_r:
            entry.pairs.update(zip(t_vals.tolist(), r_vals.tolist()))
        if fold_col in sub_meta.columns:
            folds = sub_meta[fold_col].astype(int)
            for f_val, grp_vals in vals.groupby(folds):
                entry.fold_sums[int(f_val)] += float(grp_vals.sum())
                entry.fold_counts[int(f_val)] += int(len(grp_vals))


def collect_site_state_reuse_stats(
    stats: ReuseStats,
    feature_values: pd.DataFrame,
    shap_values: pd.DataFrame,
    feature_cols: list[str],
    max_site: int = 328,
    meta_df: pd.DataFrame | None = None,
    test_ha1_col: str = "virus_ha1_sequence",
    ref_context_col: str = "serumIsolate",
    ref_ha1_col: str = "serum_ha1_sequence",
    fold_col: str = "fold",
) -> None:
    """Collect conditional site-state SHAP summaries (excluding NaN unresolved rows, Item 07)."""
    for feature in feature_cols:
        if feature not in feature_values.columns or feature not in shap_values.columns:
            continue

        change_match = re.fullmatch(r"change_(\d+)", feature)
        if change_match:
            site = int(change_match.group(1))
            if site > max_site:
                continue
            values = pd.to_numeric(feature_values[feature], errors="coerce")
            _add_stat(
                stats, (site, "change", "yes"), shap_values[feature], values.eq(1.0),
                meta_df=meta_df, test_ha1_col=test_ha1_col, ref_context_col=ref_context_col,
                ref_ha1_col=ref_ha1_col, fold_col=fold_col,
            )
            _add_stat(
                stats, (site, "change", "no"), shap_values[feature], values.eq(0.0),
                meta_df=meta_df, test_ha1_col=test_ha1_col, ref_context_col=ref_context_col,
                ref_ha1_col=ref_ha1_col, fold_col=fold_col,
            )
            continue

        virus_match = re.fullmatch(r"([A-Z])(\d+)", feature)
        if virus_match:
            aa, site_text = virus_match.groups()
            site = int(site_text)
            if site > max_site:
                continue
            values = pd.to_numeric(feature_values[feature], errors="coerce")
            _add_stat(
                stats, (site, "virus aa", aa), shap_values[feature], values.eq(1.0),
                meta_df=meta_df, test_ha1_col=test_ha1_col, ref_context_col=ref_context_col,
                ref_ha1_col=ref_ha1_col, fold_col=fold_col,
            )
            continue

        serum_match = re.fullmatch(r"(\d+)([A-Z])", feature)
        if serum_match:
            site_text, aa = serum_match.groups()
            site = int(site_text)
            if site > max_site:
                continue
            values = pd.to_numeric(feature_values[feature], errors="coerce")
            _add_stat(
                stats, (site, "sera aa", aa), shap_values[feature], values.eq(1.0),
                meta_df=meta_df, test_ha1_col=test_ha1_col, ref_context_col=ref_context_col,
                ref_ha1_col=ref_ha1_col, fold_col=fold_col,
            )


def collect_substitution_reuse_stats(
    stats: ReuseStats,
    feature_values: pd.DataFrame,
    shap_values: pd.DataFrame,
    feature_cols: list[str],
    max_site: int = 328,
    meta_df: pd.DataFrame | None = None,
    test_ha1_col: str = "virus_ha1_sequence",
    ref_context_col: str = "serumIsolate",
    ref_ha1_col: str = "serum_ha1_sequence",
    fold_col: str = "fold",
) -> None:
    """Collect conditional substitution SHAP summaries (excluding NaN unresolved pairs, Item 07)."""
    for feature in feature_cols:
        match = re.fullmatch(r"sub_(\d+)_([A-Z])_([A-Z])", feature)
        if match is None or feature not in feature_values.columns or feature not in shap_values.columns:
            continue
        site_text, from_aa, to_aa = match.groups()
        site = int(site_text)
        if site > max_site:
            continue

        substitution = f"{from_aa}{site}{to_aa}"
        values = pd.to_numeric(feature_values[feature], errors="coerce")
        _add_stat(
            stats, (site, "substitution present", substitution), shap_values[feature], values.eq(1.0),
            meta_df=meta_df, test_ha1_col=test_ha1_col, ref_context_col=ref_context_col,
            ref_ha1_col=ref_ha1_col, fold_col=fold_col,
        )
        _add_stat(
            stats, (site, "substitution absent", substitution), shap_values[feature], values.eq(0.0),
            meta_df=meta_df, test_ha1_col=test_ha1_col, ref_context_col=ref_context_col,
            ref_ha1_col=ref_ha1_col, fold_col=fold_col,
        )


def reuse_stats_to_table(
    stats: ReuseStats,
    min_ref_contexts: int = MIN_DISPLAY_REF_CONTEXTS,
    min_test_ha1: int = MIN_DISPLAY_TEST_HA1,
    min_folds: int = MIN_DISPLAY_FOLDS,
) -> pd.DataFrame:
    rows = []
    for (site, covariate_name, covariate_value), entry in stats.items():
        if entry.count == 0:
            continue
        model_type = "substitution" if covariate_name.startswith("substitution") else "site-state"
        fold_means = [
            entry.fold_sums[f] / entry.fold_counts[f]
            for f in sorted(entry.fold_counts)
            if entry.fold_counts[f] > 0
        ]
        n_folds = len(fold_means)
        fold_mean_shap = float(np.mean(fold_means)) if n_folds >= 1 else np.nan
        fold_sd_shap = float(np.std(fold_means, ddof=1)) if n_folds >= 2 else np.nan
        n_test_ha1 = len(entry.test_ha1s)
        n_ref_ctx = len(entry.ref_contexts)
        n_ref_ha1 = len(entry.ref_ha1s)
        n_pairs = len(entry.pairs)
        meets_support = bool(
            (n_ref_ctx >= min_ref_contexts)
            and (n_test_ha1 >= min_test_ha1)
            and (n_folds >= min_folds)
        )
        rows.append(
            {
                "site": site,
                "model_type": model_type,
                "covariate_name": covariate_name,
                "covariate_value": covariate_value,
                "shap_value": entry.value_sum / entry.count,
                "n_observations": int(entry.count),
                "n_distinct_test_ha1": int(n_test_ha1),
                "n_distinct_ref_contexts": int(n_ref_ctx),
                "n_distinct_ref_ha1": int(n_ref_ha1),
                "n_distinct_pairs": int(n_pairs),
                "n_folds": int(n_folds),
                "fold_mean_shap": fold_mean_shap,
                "fold_sd_shap": fold_sd_shap,
                "meets_display_support": meets_support,
            }
        )

    columns = [
        "site",
        "model_type",
        "covariate_name",
        "covariate_value",
        "shap_value",
        "n_observations",
        "n_distinct_test_ha1",
        "n_distinct_ref_contexts",
        "n_distinct_ref_ha1",
        "n_distinct_pairs",
        "n_folds",
        "fold_mean_shap",
        "fold_sd_shap",
        "meets_display_support",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(columns[:4]).reset_index(drop=True)


def format_reuse_feature_label(row: pd.Series) -> str:
    """Explicit, unambiguous display labels fixing reversed test/ref roles (Item 33)."""
    site = int(row["site"])
    model_type = str(row["model_type"])
    covariate_name = str(row["covariate_name"])
    covariate_value = str(row["covariate_value"])

    if model_type == "substitution":
        if covariate_name == "substitution absent":
            return f"{covariate_value} (absent)"
        return covariate_value

    if covariate_name == "change":
        state = "mismatch" if covariate_value.lower() in {"yes", "true", "1"} else "match"
        return f"{site}: {state}"
    if covariate_name == "virus aa":
        return f"{site}: test = {covariate_value}"
    if covariate_name == "sera aa":
        return f"{site}: ref = {covariate_value}"
    return f"{site}: {covariate_name} = {covariate_value}"


def top_signed_reuse_rows(
    reusable_shap: pd.DataFrame,
    model_type: str,
    top_n: int = 20,
    require_display_support: bool = True,
    exclude_absent_substitutions: bool = True,
) -> pd.DataFrame:
    subset = reusable_shap[reusable_shap["model_type"].eq(model_type)].copy()
    if subset.empty:
        return subset

    if exclude_absent_substitutions and model_type == "substitution":
        subset = subset[subset["covariate_name"].eq("substitution present")].copy()

    if require_display_support and "meets_display_support" in subset.columns:
        supported = subset[subset["meets_display_support"].astype(bool)].copy()
        if not supported.empty:
            subset = supported

    subset["shap_value"] = pd.to_numeric(subset["shap_value"], errors="coerce")
    subset = subset.dropna(subset=["shap_value"])
    subset["abs_shap_value"] = subset["shap_value"].abs()
    subset = subset.sort_values(
        ["abs_shap_value", "site", "covariate_name", "covariate_value"],
        ascending=[False, True, True, True],
    ).head(top_n)
    subset["label"] = subset.apply(format_reuse_feature_label, axis=1)
    return subset


def save_signed_reusable_shap_figure(
    reusable_shap: pd.DataFrame,
    out_path: str | Path,
    top_n: int = 20,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    panel_specs = [
        ("site-state", "A", "Site-state model (feature present)"),
        ("substitution", "B", "Substitution model (ref → test present)"),
    ]
    panel_rows = {
        model_type: top_signed_reuse_rows(
            reusable_shap,
            model_type=model_type,
            top_n=top_n,
            require_display_support=True,
            exclude_absent_substitutions=True,
        )
        for model_type, _, _ in panel_specs
    }

    # Colorblind-accessible Okabe-Ito sky blue / vermilion-orange pair
    positive_color = "#0072B2"
    negative_color = "#D55E00"
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 8.8))

    for ax, (model_type, panel_label, title) in zip(axes, panel_specs):
        plot_df = panel_rows[model_type].iloc[::-1].copy()
        if plot_df.empty:
            ax.text(0.5, 0.5, "No supported SHAP values available", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        values = plot_df["shap_value"].to_numpy(dtype=float)
        labels = plot_df["label"].tolist()
        y = np.arange(len(plot_df))
        colors = [positive_color if value >= 0 else negative_color for value in values]
        ax.barh(y, values, color=colors, edgecolor="white", linewidth=0.6)
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel(r"Mean conditional signed SHAP ($\log_2$ residual titer units)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.text(
            -0.18,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        axis_limit = 1.15 * (float(np.max(np.abs(values))) or 1.0)
        ax.set_xlim(-axis_limit, axis_limit)
        ax.grid(axis="x", color="#d9d9d9", linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_facecolor("white")
        sns.despine(ax=ax)

    fig.tight_layout(w_pad=4.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
