#!/usr/bin/env python3
"""Generate summary TSVs for Tables 1 & S2-S4, 1998-2011 amino acid comparisons, and Figure 1."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_sites import HARVEY2023_PIP95_SITE_ROWS, KOEL2013_H3_SITE_ROWS, NEHER2016_H3_SITE_ROWS, SHAH2024_H3_SITE_ROWS

TEST, REF = "virus_ha1_sequence", "serum_ha1_sequence"
YEARS = ["virusYear", "serumYear"]
COUNTS = [
    "n_observations",
    "n_distinct_test_ha1",
    "n_distinct_ref_contexts",
    "n_distinct_ref_ha1",
    "n_distinct_pairs",
    "n_folds",
    "meets_display_support",
]
ANY_HI = (
    {int(r["site"]) for r in KOEL2013_H3_SITE_ROWS}
    | {int(r["site"]) for r in NEHER2016_H3_SITE_ROWS}
    | {int(r["site"]) for r in HARVEY2023_PIP95_SITE_ROWS}
    | {int(r["site"]) for r in SHAH2024_H3_SITE_ROWS}
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nb-dir", type=Path, default=ROOT / "H3N2" / "output")
    p.add_argument("--wic-dir", type=Path, default=ROOT / "H3N2-WIC-no-egg-no-mixed-no-unknown" / "output" / "modeling")
    p.add_argument("--nb-oof", type=Path, default=None, help="Optional override for Neher/Bedford OOF predictions CSV.")
    p.add_argument("--wic-oof", type=Path, default=None, help="Optional override for filtered WIC OOF predictions TSV.")
    p.add_argument("--tables-dir", type=Path, default=ROOT / "results" / "tables")
    p.add_argument("--figures-dir", type=Path, default=ROOT / "results" / "figures")
    return p.parse_args()


def topk(df: pd.DataFrame, col: str, k: int) -> set[int]:
    s = df.sort_values([col, "site"], ascending=[False, True])
    return {int(v) for v in s.iloc[:k]["site"]}


def build_rank_overlap(nb_dir: Path, wic_dir: Path) -> tuple[pd.DataFrame, set[int]]:
    nb_site = pd.read_csv(nb_dir / "H3N2_site_summary.tsv", sep="\t")
    wic_site = pd.read_csv(wic_dir / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_site_summary.tsv", sep="\t")
    nb_ctrl = pd.read_csv(nb_dir / "H3N2_outcome_free_site_controls.tsv", sep="\t")
    wic_ctrl = pd.read_csv(wic_dir / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_outcome_free_site_controls.tsv", sep="\t")
    nb_shuf = pd.read_csv(nb_dir / "H3N2_shuffled_outcome_site_summary.tsv", sep="\t")
    wic_shuf = pd.read_csv(wic_dir / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_shuffled_outcome_site_summary.tsv", sep="\t")

    primary_shared = topk(nb_site, "mean_abs_shap", 30) & topk(wic_site, "mean_abs_shap", 30)
    specs = [
        ("Fitted model", nb_site, wic_site, "mean_abs_shap"),
        ("Mismatch frequency", nb_ctrl, wic_ctrl, "mismatch_frequency"),
        ("Diversity across assays", nb_ctrl, wic_ctrl, "assay_weighted_entropy"),
        ("Diversity across sequences", nb_ctrl, wic_ctrl, "unique_ha1_entropy"),
        ("Shuffled outcomes", nb_shuf, wic_shuf, "mean_abs_shap"),
    ]
    rows = []
    for label, d_nb, d_wic, col in specs:
        n30, w30 = topk(d_nb, col, 30), topk(d_wic, col, 30)
        n15, w15 = topk(d_nb, col, 15), topk(d_wic, col, 15)
        both30 = n30 & w30
        only1 = n30 ^ w30
        rows.append(
            {
                "ranking": label,
                "shared_top30": len(both30),
                "shared_top15": len(n15 & w15),
                "also_in_primary_11": len(both30 & primary_shared),
                "both_on_HI_list": f"{len(both30 & ANY_HI)}/{len(both30)}",
                "only_one_on_HI_list": f"{len(only1 & ANY_HI)}/{len(only1)}",
            }
        )
    return pd.DataFrame(rows), primary_shared


def load_archive_flags(folder: Path, is_wic: bool, oof_override: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    sep = "\t" if is_wic else ","
    context = "serumSequenceId" if is_wic else "serumIsolate"
    extra = (
        ["virusStrain", "serumStrain", "virusSequenceId", "assay_year"]
        if is_wic
        else ["virus_strain_matched", "serum_strain_matched", *YEARS]
    )
    keys = [TEST, REF, context, *extra]
    (matrix,) = folder.glob("*_substitution_feature_matrix.*")
    pred = oof_override if oof_override is not None else next(folder.glob("*_oof_predictions.*"))

    m = pd.read_csv(matrix, sep=sep, usecols=lambda c: c in keys + YEARS or c.startswith("sub_"))
    o = pd.read_csv(pred, sep=sep, usecols=keys + ["fold", "is_scorable"])
    assert len(m) == len(o), f"Row count mismatch between {matrix.name} and {pred.name}"
    assert o.groupby(TEST).fold.nunique().max() == 1
    m["fold"] = m[TEST].map(o.drop_duplicates(TEST).set_index(TEST).fold)
    m = m.sort_values("fold", kind="stable", ignore_index=True)
    assert m[keys + ["fold"]].equals(o[keys + ["fold"]]), "Feature matrix and OOF rows do not align"

    m = m.loc[o["is_scorable"].astype(bool)].copy()
    m["sample"] = True
    if is_wic:
        (sample_path,) = folder.glob("*_shap_sample_rows.tsv")
        saved = pd.read_csv(sample_path, sep="\t", usecols=keys + ["fold"])
        indices = np.concatenate(
            [np.sort(np.random.default_rng(42 + int(f)).choice(g.index, 2500, replace=False)) for f, g in m.groupby("fold")]
        )
        assert m.loc[indices, saved.columns].reset_index(drop=True).equals(saved)
        m["sample"] = m.index.isin(indices)

    m["test"] = m["virusYear"].between(1998, 2011)
    m["both"] = m["test"] & m["serumYear"].between(1998, 2011)
    m["full"] = True
    m["sample_both"] = m["sample"] & m["both"]

    meta = m[["full", "sample", "both", "test", "sample_both", *YEARS, "fold"]].reset_index(drop=True)
    for col, name in [(TEST, "test_group"), (context, "context"), (REF, "ref_group")]:
        meta[name] = pd.factorize(m[col])[0]
    meta["pair"] = pd.factorize(pd.MultiIndex.from_frame(meta[["test_group", "context"]]))[0]

    indicators = m.filter(regex="^sub_")
    rows, cols = np.where(indicators.to_numpy() == 1)
    flags = meta.iloc[rows].copy()
    flags["type"] = pd.Categorical.from_codes(cols, indicators.columns)
    flags["site"] = np.array([int(c.split("_")[1]) for c in indicators.columns])[cols]
    return meta, flags


def count_types(flags: pd.DataFrame, mask_col: str) -> pd.DataFrame:
    grouped = flags[flags[mask_col]].groupby("type", observed=True)
    c = grouped[["test_group", "context", "ref_group", "pair", "fold"]].nunique()
    c.insert(0, "rows", grouped.size())
    c["meets"] = (c["context"] >= 5) & (c["test_group"] >= 10) & (c["fold"] >= 3)
    c.columns = COUNTS
    c["site"] = grouped["site"].first()
    c.index = c.index.astype(object)
    return c


def summarize_pair(a: pd.DataFrame, b: pd.DataFrame, nb_meta: pd.DataFrame, wic_meta: pd.DataFrame, subset: str) -> dict:
    shared = a.index.intersection(b.index)
    supported = shared[a.loc[shared, "meets_display_support"] & b.loc[shared, "meets_display_support"]]
    union = len(a.index.union(b.index))
    g_nb, g_wic = nb_meta[nb_meta[subset]], wic_meta[wic_meta[subset]]
    return {
        "subset": subset,
        "positions": 11,
        "shared": len(shared),
        "union": union,
        "shared_sites": int(a.loc[shared, "site"].nunique()),
        "supported_both": len(supported),
        "supported_sites": int(a.loc[supported, "site"].nunique()),
        "nb_assays": len(g_nb),
        "nb_tests": int(g_nb["test_group"].nunique()),
        "nb_contexts": int(g_nb["context"].nunique()),
        "nb_types": len(a),
        "nb_occurrences": int(a["n_observations"].sum()),
        "nb_shared_occurrences": int(a.loc[shared, "n_observations"].sum()),
        "nb_pair_types": int(a["n_distinct_pairs"].sum()),
        "nb_shared_pair_types": int(a.loc[shared, "n_distinct_pairs"].sum()),
        "wic_assays": len(g_wic),
        "wic_tests": int(g_wic["test_group"].nunique()),
        "wic_contexts": int(g_wic["context"].nunique()),
        "wic_types": len(b),
        "wic_occurrences": int(b["n_observations"].sum()),
        "wic_shared_occurrences": int(b.loc[shared, "n_observations"].sum()),
        "wic_pair_types": int(b["n_distinct_pairs"].sum()),
        "wic_shared_pair_types": int(b.loc[shared, "n_distinct_pairs"].sum()),
    }


def draw_figure1(rank_df: pd.DataFrame, comp_df: pd.DataFrame, out_pdf: Path) -> None:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": False})
    b = comp_df.loc[comp_df["subset"] == "both"].iloc[0]
    color, ink, muted, gray, line = "#086776", "#172E3B", "#485E6A", "#D9E2E6", "#B8C8CF"

    fig = plt.figure(figsize=(6.25, 5.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 620), ylim=(0, 550))
    ax.axis("off")

    def txt(x, y, label, size=9, c=ink, bold=False, align="left"):
        ax.text(x, y, label, va="center", ha=align, fontsize=size, color=c, fontweight="bold" if bold else "normal")

    def box(x, y, w, h, c):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=c, edgecolor="none"))

    def title(letter, y, label):
        txt(1, y, letter, 12, color, True)
        txt(29, y, label, 10.5, ink, True)

    title("A", 531, "Positions in the top 30 in both datasets")
    y = 491
    for tick in (0, 5, 10, 15):
        x = 229 + tick * 23
        ax.plot([x, x], [339, 506], lw=0.65, color=gray, zorder=-2)
        txt(x, 322, str(tick), 8.6, muted, align="center")
    for j, row in enumerate(rank_df.itertuples(index=False)):
        value = int(row.shared_top30)
        c = color if j == 0 else "#758A96"
        txt(4, y, str(row.ranking), 8.8, ink, j == 0)
        box(229, y - 9, 23 * value, 18, c)
        txt(237 + 23 * value, y, str(value), 9, ink, True)
        y -= 34

    ax.plot([1, 618], [300, 300], color=line, lw=0.7)
    box(4, 267, 15, 13, color)
    txt(26, 274, "Observed in both datasets", 8.65)
    box(314, 267, 15, 13, gray)
    txt(336, 274, "Observed in one dataset only", 8.65)

    for y0, letter, label, numer, denom in [
        (238, "B", "Distinct amino acid differences, 1998–2011", "shared", "types"),
        (116, "C", "All observed mismatches, 1998–2011", "shared_occurrences", "occurrences"),
    ]:
        title(letter, y0, label)
        for j, (key, name) in enumerate([("nb", "Neher/Bedford"), ("wic", "Filtered WIC")]):
            yy = y0 - 42 - 38 * j
            n = int(b["shared" if letter == "B" else f"{key}_{numer}"])
            d = int(b[f"{key}_{denom}"])
            x, w = 143, 331
            txt(4, yy, name, 9)
            box(x, yy - 13, w, 26, gray)
            box(x, yy - 13, w * n / d, 26, color)
            txt(x + 9, yy, f"{100 * n / d:.1f}%", 8.9, "white", True)
            txt(615, yy, f"{n:,} / {d:,}", 8.9, ink, False, "right")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_pdf,
        metadata={"Title": "Shared positions and amino acid comparisons in two H3N2 datasets", "CreationDate": None},
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    rank_df, fixed_sites = build_rank_overlap(args.nb_dir, args.wic_dir)
    rank_df.to_csv(args.tables_dir / "rank_overlap.tsv", sep="\t", index=False)

    nb_meta, nb_flags = load_archive_flags(args.nb_dir, is_wic=False, oof_override=args.nb_oof)
    wic_meta, wic_flags = load_archive_flags(args.wic_dir, is_wic=True, oof_override=args.wic_oof)

    comp_rows = []
    denom_rows = []
    for subset in ["sample", "full", "both", "test", "sample_both"]:
        for name, meta in [("nb", nb_meta), ("wic", wic_meta)]:
            g = meta[meta[subset]]
            denom_rows.append(
                {
                    "subset": subset,
                    "archive": name,
                    "assays": len(g),
                    "tests": int(g["test_group"].nunique()),
                    "contexts": int(g["context"].nunique()),
                    "pairs": int(g["pair"].nunique()),
                    "folds": int(g["fold"].nunique()),
                    "test_years": int(g["virusYear"].nunique()),
                    "ref_years": int(g["serumYear"].nunique()),
                }
            )
        if subset != "sample_both":
            a = count_types(nb_flags, subset)
            b = count_types(wic_flags, subset)
            comp_rows.append(
                summarize_pair(
                    a[a["site"].isin(fixed_sites)],
                    b[b["site"].isin(fixed_sites)],
                    nb_meta,
                    wic_meta,
                    subset,
                )
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(args.tables_dir / "comparison_counts.tsv", sep="\t", index=False)
    pd.DataFrame(denom_rows).to_csv(args.tables_dir / "denominators.tsv", sep="\t", index=False)

    years_df = (
        pd.DataFrame(
            {
                f"{name}_{year}": meta.loc[meta["both"], year].value_counts()
                for name, meta in [("nb", nb_meta), ("wic", wic_meta)]
                for year in YEARS
            }
        )
        .reindex(range(1998, 2012))
        .fillna(0)
        .astype(int)
    )
    years_df.to_csv(args.tables_dir / "years.tsv", sep="\t", index_label="year")

    # Export focused paired differences and performance subset if Stage 9 tables exist
    s1_path = args.tables_dir / "table_s1_model_performance.tsv"
    if s1_path.exists():
        s1 = pd.read_csv(s1_path, sep="\t")
        if "report_version" in s1.columns:
            s1 = s1[s1["report_version"] != "previous_analysis"]
        s1.to_csv(args.tables_dir / "performance.tsv", sep="\t", index=False)

    boot_path = args.tables_dir / "table_s_cluster_bootstrap_contrasts.tsv"
    if boot_path.exists():
        boot = pd.read_csv(boot_path, sep="\t")
        keep = {
            ("Neher/Bedford", "site_state_vs_substitution"),
            ("WIC (strict CELL)", "site_state_vs_substitution"),
            ("Patristic sensitivity", "nb_patristic_vs_primary"),
            ("Patristic sensitivity", "wic_strict_patristic_vs_primary"),
        }
        mask = [tuple(x) in keep for x in zip(boot["collection"], boot["contrast"])]
        boot.loc[mask].to_csv(args.tables_dir / "paired_differences.tsv", sep="\t", index=False)

    draw_figure1(rank_df, comp_df, args.figures_dir / "fig1_comparisons.pdf")

    # Gather Figs. S1-S2 alongside Fig. 1 and Fig. S3 in results/figures/
    for src, dst_name in [
        (args.nb_dir / "figures" / "H3N2_site_component_top30.pdf", "figS1_neher_bedford_top30.pdf"),
        (
            args.wic_dir / "figures" / "H3N2_WIC_HA1_NO_EGG_MIXED_UNKNOWN_site_component_top30.pdf",
            "figS2_wic_filtered_top30.pdf",
        ),
    ]:
        if src.exists():
            shutil.copy2(src, args.figures_dir / dst_name)

    print(f"Wrote overview tables to {args.tables_dir} and Figure 1 to {args.figures_dir / 'fig1_comparisons.pdf'}")


if __name__ == "__main__":
    main()
