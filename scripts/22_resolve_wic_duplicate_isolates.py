#!/usr/bin/env python3
"""Resolve GISAID isolate candidates per WIC strain across immutable local FASTAs (Items 02, 03, 08)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from common import AMBIGUOUS_AA, STANDARD_AA, read_fasta, write_fasta
from wic_name_utils import canonical_strain, normalize_key
from wic_provenance import (
    alias_keys_for_strain,
    load_combined_gisaid_pool,
    load_gisaid_xls_metadata,
)

HA1_COMPLETE_MIN_LEN = 328


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping",
        default="H3N2-WIC/metadata/H3N2_WIC_gisaid_isolate_id_mapping.tsv",
        help="Original WIC strain to GISAID isolate-ID mapping table.",
    )
    parser.add_argument(
        "--manifest",
        default="H3N2-WIC/manifests/H3N2_WIC_seq_manifest_gisaidfill.tsv",
        help="WIC sequence manifest covering all HI strains (including Harvey repo strains).",
    )
    parser.add_argument(
        "--gisaid-fasta",
        default="H3N2-WIC/data/raw/gisaid/gisaid_epiflu_sequence.fasta",
        help="Immutable original local WIC GISAID FASTA.",
    )
    parser.add_argument(
        "--supplement-gisaid-fasta",
        default="H3N2-WIC/data/raw/gisaid/gisaid_epiflu_sequence_cell_or_orig_supplement.fasta",
        help="Immutable supplemental cell-or-original GISAID FASTA (Item 08).",
    )
    parser.add_argument(
        "--h3n2-gisaid-fasta",
        default="H3N2/gisaid_sequences.fasta",
        help="Immutable Neher/Bedford GISAID FASTA cross-checked for exact matches.",
    )
    parser.add_argument(
        "--xls-glob",
        default="H3N2-WIC/data/raw/gisaid/gisaid_meta_*.xls",
        help="Glob for immutable GISAID EpiFlu .xls metadata exports.",
    )
    parser.add_argument(
        "--reference-fasta",
        default="H3N2/genbank_sequences.fasta",
        help="FASTA containing mature HA reference AF348179 (A/HongKong/1/1968).",
    )
    parser.add_argument(
        "--reference-accession",
        default="AF348179",
        help="Accession ID of full-length A/HongKong/1/1968 reference protein.",
    )
    parser.add_argument(
        "--signal-peptide-length",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--ha1-length",
        type=int,
        default=328,
    )
    parser.add_argument(
        "--candidate-audit",
        default="H3N2-WIC/output/H3N2_WIC_gisaid_candidate_audit.tsv",
        help="Full candidate audit table with one row per normalized strain key / isolate ID.",
    )
    parser.add_argument(
        "--canonical-table",
        default="H3N2-WIC/metadata/H3N2_WIC_gisaid_canonical_isolates.tsv",
        help="Canonical isolate choice per normalized WIC strain key.",
    )
    parser.add_argument(
        "--canonical-fasta",
        default="H3N2-WIC/data/intermediate/H3N2_WIC_gisaid_canonical_ha.fasta",
        help="Canonical FASTA keyed by whitespace-free EPI_ISL isolate ID (Item 02).",
    )
    parser.add_argument(
        "--summary",
        default="H3N2-WIC/output/H3N2_WIC_gisaid_duplicate_resolution_summary.tsv",
        help="Summary of duplicate-resolution outcomes.",
    )
    return parser.parse_args()


def prescreen_ha1_qc(
    seq: str,
    ref_ha1: str,
    max_gap_fraction: float = 0.05,
    max_ambiguous_fraction: float = 0.02,
) -> tuple[bool, int, int]:
    """Fast 6-mer offset prescreen against mature HA1 1-328 to avoid selecting truncated/deleted isolates."""
    n_ref = len(ref_ha1)
    n_seq = len(seq)
    if n_seq < int(n_ref * (1.0 - max_gap_fraction)):
        return False, n_ref, 0

    k = 6
    ref_kmers: dict[str, list[int]] = defaultdict(list)
    for i in range(n_ref - k + 1):
        ref_kmers[ref_ha1[i : i + k]].append(i)

    votes: Counter[int] = Counter()
    for j in range(n_seq - k + 1):
        sub = seq[j : j + k]
        if sub in ref_kmers:
            for i in ref_kmers[sub]:
                votes[j - i] += 1

    cand_offs = [off for off, _ in votes.most_common(5)] if votes else [0, 16]
    best_score = -1
    best_off = 0
    best_ov = 0
    for off in cand_offs:
        r_start = max(0, -off)
        r_end = min(n_ref, n_seq - off)
        ov = r_end - r_start
        if ov < 50:
            continue
        matches = sum(seq[off + i] == ref_ha1[i] for i in range(r_start, r_end))
        if matches > best_score:
            best_score = matches
            best_off = off
            best_ov = ov

    if best_ov < 50 or (best_score / best_ov) < 0.55:
        return False, n_ref, 0

    window = [seq[best_off + i] if 0 <= best_off + i < n_seq else "-" for i in range(n_ref)]
    n_gap = sum(1 for c in window if c == "-")
    nongap = [c for c in window if c != "-"]
    n_ambig = sum(1 for c in nongap if c in AMBIGUOUS_AA or c not in STANDARD_AA)
    g_frac = n_gap / float(n_ref)
    a_frac = (n_ambig / float(len(nongap))) if nongap else 1.0
    return (g_frac <= max_gap_fraction and a_frac <= max_ambiguous_fraction), n_gap, n_ambig


def seq_distance(seq_a: str, seq_b: str) -> int:
    if len(seq_a) != len(seq_b):
        return abs(len(seq_a) - len(seq_b)) + sum(a != b for a, b in zip(seq_a, seq_b))
    return sum(a != b for a, b in zip(seq_a, seq_b))


def choose_reason(
    chosen: pd.Series,
    group: pd.DataFrame,
    group_n_ids: int,
    group_n_unique_sequences: int,
    selected_class: str,
    group_n_selected_class_variants: int,
    top_count: int,
    second_count: int,
) -> str:
    if group_n_ids == 1:
        return "single_isolate_id"
    if group_n_unique_sequences == 1:
        return "identical_sequences"
    if bool(chosen["ha1_prescreen_pass"]) and bool((~group["ha1_prescreen_pass"]).any()):
        return "prefer_ha1_qc_passing"
    if bool(chosen["is_strict_cell_or_orig"]) and bool((~group["is_strict_cell_or_orig"]).any()):
        return "prefer_strict_cell_or_original"
    if selected_class == "ha1_complete" and bool((~group["is_ha1_complete"]).any()):
        return "prefer_complete_ha1"
    if group_n_selected_class_variants == 1:
        return "prefer_complete_ha1" if selected_class == "ha1_complete" else "prefer_longest_available"

    selected_group = (
        group[group["is_ha1_complete"]].copy()
        if selected_class == "ha1_complete"
        else group[group["is_max_length"]].copy()
    )
    min_passage_score = int(selected_group["source_passage_score"].min())
    if int(chosen["source_passage_score"]) == min_passage_score and min_passage_score < int(
        selected_group["source_passage_score"].max()
    ):
        return "prefer_passage_class"
    if int(chosen["variant_count_at_max_length"]) == top_count and top_count > second_count:
        return (
            "prefer_modal_ha1_complete_variant"
            if selected_class == "ha1_complete"
            else "prefer_modal_longest_variant"
        )
    if int(chosen["ambiguity_count"]) == int(selected_group["ambiguity_count"].min()):
        return "prefer_low_ambiguity"
    return "tie_break"


def main() -> None:
    args = parse_args()

    # Load mature HA1 1-328 reference from A/HongKong/1/1968 (AF348179) for QC prescreening.
    ref_records = read_fasta(args.reference_fasta)
    if args.reference_accession not in ref_records:
        raise FileNotFoundError(
            f"Reference accession {args.reference_accession!r} not found in {args.reference_fasta}"
        )
    ref_full = ref_records[args.reference_accession]
    ref_ha1 = ref_full[args.signal_peptide_length : args.signal_peptide_length + args.ha1_length]
    if len(ref_ha1) != args.ha1_length:
        raise ValueError(f"Expected {args.ha1_length} aa reference HA1, got {len(ref_ha1)}")

    # Load all 7 XLS metadata files + all 3 immutable local GISAID FASTAs.
    xls_by_id, xls_by_key = load_gisaid_xls_metadata(args.xls_glob)
    fasta_sources: dict[str, Path] = {
        "wic_raw": Path(args.gisaid_fasta),
    }
    if args.supplement_gisaid_fasta and Path(args.supplement_gisaid_fasta).exists():
        fasta_sources["wic_supp"] = Path(args.supplement_gisaid_fasta)
    if args.h3n2_gisaid_fasta and Path(args.h3n2_gisaid_fasta).exists():
        fasta_sources["h3n2_gisaid"] = Path(args.h3n2_gisaid_fasta)

    pool = load_combined_gisaid_pool(fasta_sources, xls_by_id=xls_by_id)

    # Index pool by header strain normalized key as well (fallback when isolate is outside XLS date span).
    pool_by_header_key: dict[str, list[str]] = defaultdict(list)
    for iid, meta in pool.items():
        hk = normalize_key(str(meta.get("header_strain", "")))
        if hk:
            pool_by_header_key[hk].append(iid)

    # Gather all WIC normalized strain keys from manifest + original mapping table.
    manifest = pd.read_csv(args.manifest, sep="\t", low_memory=False)
    mapping_path = Path(args.mapping)
    mapping = pd.read_csv(mapping_path, sep="\t", low_memory=False) if mapping_path.exists() else pd.DataFrame(columns=["query_strain", "Isolate_Id"])

    key_to_display_strain: dict[str, str] = {}
    key_to_candidate_ids: dict[str, set[str]] = defaultdict(set)
    key_to_query_strains: dict[str, set[str]] = defaultdict(set)

    for row in manifest.to_dict("records"):
        st = str(row["strain"])
        k = normalize_key(canonical_strain(st))
        if not k:
            continue
        if k not in key_to_display_strain:
            key_to_display_strain[k] = canonical_strain(st)
        q = "" if pd.isna(row.get("gisaid_query_strain")) else str(row.get("gisaid_query_strain")).strip()
        if q:
            key_to_query_strains[k].add(q)
        for col in ("gisaid_selected_isolate_id", "accession"):
            val = "" if pd.isna(row.get(col)) else str(row.get(col)).strip().upper()
            if val.startswith("EPI_ISL_") and val in pool:
                key_to_candidate_ids[k].add(val)

    for row in mapping.to_dict("records"):
        q = str(row["query_strain"]).strip()
        iid = str(row["Isolate_Id"]).strip().upper()
        k = normalize_key(canonical_strain(q))
        if not k:
            continue
        if k not in key_to_display_strain:
            key_to_display_strain[k] = canonical_strain(q)
        key_to_query_strains[k].add(q)
        if iid in pool:
            key_to_candidate_ids[k].add(iid)

    # Expand candidate IDs via exact + verified alias keys in XLS metadata and local FASTA headers.
    for k, disp in list(key_to_display_strain.items()):
        search_names = {disp} | key_to_query_strains.get(k, set())
        alias_keys: list[str] = []
        for nm in sorted(search_names):
            for ak in alias_keys_for_strain(nm):
                if ak not in alias_keys:
                    alias_keys.append(ak)
        for ak in alias_keys:
            for r in xls_by_key.get(ak, []):
                iid = r["Isolate_Id"]
                if iid in pool:
                    key_to_candidate_ids[k].add(iid)
            for iid in pool_by_header_key.get(ak, []):
                key_to_candidate_ids[k].add(iid)

    # Prescreen every referenced candidate EPI_ISL once for HA1 QC.
    referenced_ids = {iid for ids in key_to_candidate_ids.values() for iid in ids}
    prescreen_cache: dict[str, tuple[bool, int, int]] = {}
    for iid in sorted(referenced_ids):
        prescreen_cache[iid] = prescreen_ha1_qc(str(pool[iid]["sequence"]), ref_ha1)

    rows = []
    for k in sorted(key_to_candidate_ids.keys()):
        cids = sorted(key_to_candidate_ids[k])
        if not cids:
            continue
        disp = key_to_display_strain[k]
        for iid in cids:
            meta = pool[iid]
            qc_pass, n_gap, n_ambig = prescreen_cache[iid]
            p_cls = str(meta["source_passage_class"])
            rows.append(
                {
                    "normalized_strain_key": k,
                    "query_strain": disp,
                    "Isolate_Id": iid,
                    "Isolate_Name": str(meta.get("xls_isolate_name", "")) or str(meta["header_strain"]),
                    "Collection_Date": str(meta.get("xls_collection_date", "")),
                    "Location": str(meta.get("xls_location", "")),
                    "Host": str(meta.get("xls_host", "")),
                    "metadata_file": str(meta.get("xls_metadata_file", "")),
                    "source_fasta_tag": str(meta["source_fasta_tag"]),
                    "header_strain": str(meta["header_strain"]),
                    "header_collection_date": str(meta["header_collection_date"]),
                    "header_passage": str(meta["header_passage"]),
                    "header_submission_date": str(meta["header_submission_date"]),
                    "header_lab": str(meta["header_lab"]),
                    "header_raw": str(meta["header_raw"]),
                    "sequence_length": int(meta["sequence_length"]),
                    "ambiguity_count": int(meta["ambiguity_count"]),
                    "sequence_hash": str(meta["sequence_hash"]),
                    "sequence_sha256": str(meta["sequence_sha256"]),
                    "sequence_raw": str(meta["sequence"]),
                    "source_passage_raw": str(meta["source_passage_raw"]),
                    "source_passage_class": p_cls,
                    "source_passage_detail": str(meta["source_passage_detail"]),
                    "source_passage_score": int(meta["source_passage_score"]),
                    "source_passage_burden": int(meta["source_passage_burden"]),
                    "is_strict_cell_or_orig": p_cls in {"cell", "original"},
                    "ha1_prescreen_pass": bool(qc_pass),
                    "ha1_prescreen_gaps": int(n_gap),
                    "ha1_prescreen_ambig": int(n_ambig),
                }
            )

    if not rows:
        raise RuntimeError("No GISAID candidate sequences resolved against the local FASTA pool.")

    audit = pd.DataFrame(rows)
    chosen_rows = []
    chosen_fasta: dict[str, str] = {}
    audit_parts = []

    for norm_key, group in audit.groupby("normalized_strain_key", sort=True):
        group = group.copy()
        group_n_ids = int(group["Isolate_Id"].nunique())
        group_n_unique_sequences = int(group["sequence_sha256"].nunique())
        max_len = int(group["sequence_length"].max())
        group["is_max_length"] = group["sequence_length"] == max_len
        group["is_ha1_complete"] = group["sequence_length"] >= HA1_COMPLETE_MIN_LEN

        if bool(group["is_ha1_complete"].any()):
            selected_class = "ha1_complete"
            selected_group = group[group["is_ha1_complete"]].copy()
        else:
            selected_class = "longest_available"
            selected_group = group[group["is_max_length"]].copy()

        max_len_group = group[group["is_max_length"]].copy()
        variant_counts = selected_group["sequence_sha256"].value_counts()
        group["variant_count_at_max_length"] = group["sequence_sha256"].map(variant_counts).fillna(0).astype(int)
        group_n_max_length_variants = int(max_len_group["sequence_sha256"].nunique())
        group_n_selected_class_variants = int(selected_group["sequence_sha256"].nunique())

        unique_selected = (
            selected_group.drop_duplicates("sequence_sha256")[["sequence_sha256", "sequence_raw"]].to_dict("records")
        )
        pairwise_diffs = [
            seq_distance(a["sequence_raw"], b["sequence_raw"]) for a, b in combinations(unique_selected, 2)
        ]
        min_pairwise_diff_selected = min(pairwise_diffs) if pairwise_diffs else 0
        max_pairwise_diff_selected = max(pairwise_diffs) if pairwise_diffs else 0

        group["ha1_prescreen_sort"] = (~group["ha1_prescreen_pass"]).astype(int)
        group["strict_co_sort"] = (~group["is_strict_cell_or_orig"]).astype(int)
        group["is_ha1_complete_sort"] = (~group["is_ha1_complete"]).astype(int)
        group = group.sort_values(
            by=[
                "ha1_prescreen_sort",
                "strict_co_sort",
                "is_ha1_complete_sort",
                "source_passage_score",
                "ambiguity_count",
                "variant_count_at_max_length",
                "source_passage_burden",
                "Collection_Date",
                "Isolate_Id",
            ],
            ascending=[True, True, True, True, True, False, True, True, True],
        ).reset_index(drop=True)

        chosen = group.iloc[0].copy()
        top_counts = variant_counts.tolist()
        top_count = top_counts[0] if top_counts else 0
        second_count = top_counts[1] if len(top_counts) > 1 else 0
        top_frac = top_count / int(max_len_group.shape[0]) if len(max_len_group) else 0.0
        selection_reason = choose_reason(
            chosen,
            group,
            group_n_ids,
            group_n_unique_sequences,
            selected_class,
            group_n_selected_class_variants,
            top_count,
            second_count,
        )
        review_flag = bool(
            (group_n_selected_class_variants > 1 and top_frac <= 0.5)
            or (group_n_selected_class_variants > 1 and max_pairwise_diff_selected >= 4)
            or (
                chosen["source_passage_class"] in {"egg", "mixed"}
                and int(selected_group["source_passage_score"].min()) < int(chosen["source_passage_score"])
            )
        )

        group["group_n_ids"] = group_n_ids
        group["group_n_unique_sequences"] = group_n_unique_sequences
        group["group_max_length"] = max_len
        group["group_n_max_length_variants"] = group_n_max_length_variants
        group["group_selected_class"] = selected_class
        group["group_n_selected_class_variants"] = group_n_selected_class_variants
        group["group_top_variant_count"] = top_count
        group["group_second_variant_count"] = second_count
        group["group_top_variant_fraction"] = top_frac
        group["group_min_pairwise_diff_selected_class"] = min_pairwise_diff_selected
        group["group_max_pairwise_diff_selected_class"] = max_pairwise_diff_selected
        group["selection_reason"] = selection_reason
        group["review_flag"] = review_flag
        group["chosen_isolate"] = group["Isolate_Id"] == chosen["Isolate_Id"]
        audit_parts.append(group)

        chosen_out = chosen.to_dict()
        chosen_out.update(
            {
                "group_n_ids": group_n_ids,
                "group_n_unique_sequences": group_n_unique_sequences,
                "group_max_length": max_len,
                "group_n_max_length_variants": group_n_max_length_variants,
                "group_selected_class": selected_class,
                "group_n_selected_class_variants": group_n_selected_class_variants,
                "group_top_variant_count": top_count,
                "group_second_variant_count": second_count,
                "group_top_variant_fraction": top_frac,
                "group_min_pairwise_diff_selected_class": min_pairwise_diff_selected,
                "group_max_pairwise_diff_selected_class": max_pairwise_diff_selected,
                "selection_reason": selection_reason,
                "review_flag": review_flag,
            }
        )
        chosen_rows.append(chosen_out)
        # Key canonical FASTA by whitespace-free EPI_ISL isolate ID (Item 02).
        iso_id = str(chosen["Isolate_Id"])
        raw_seq = str(chosen["sequence_raw"])
        if iso_id in chosen_fasta and chosen_fasta[iso_id] != raw_seq:
            raise RuntimeError(f"Conflicting sequences for canonical Isolate_Id {iso_id}")
        chosen_fasta[iso_id] = raw_seq

    audit_out = pd.concat(audit_parts, ignore_index=True)
    canonical = pd.DataFrame(chosen_rows)

    drop_helper_cols = ["sequence_raw", "ha1_prescreen_sort", "strict_co_sort", "is_ha1_complete_sort"]
    audit_out = audit_out.drop(columns=drop_helper_cols, errors="ignore")
    canonical_out = canonical.drop(columns=drop_helper_cols, errors="ignore")

    candidate_audit_path = Path(args.candidate_audit)
    canonical_table_path = Path(args.canonical_table)
    canonical_fasta_path = Path(args.canonical_fasta)
    summary_path = Path(args.summary)
    for p in (candidate_audit_path, canonical_table_path, canonical_fasta_path, summary_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    audit_out.to_csv(candidate_audit_path, sep="\t", index=False)
    canonical_out.to_csv(canonical_table_path, sep="\t", index=False)
    write_fasta(chosen_fasta, str(canonical_fasta_path))

    summary_rows = [
        {"metric": "local_gisaid_pool_unique_ids", "value": int(len(pool))},
        {"metric": "matched_normalized_strain_keys", "value": int(canonical_out["normalized_strain_key"].nunique())},
        {"metric": "canonical_unique_isolate_ids", "value": int(canonical_out["Isolate_Id"].nunique())},
        {"metric": "total_candidate_rows", "value": int(audit_out.shape[0])},
        {"metric": "strain_keys_with_multiple_ids", "value": int((canonical_out["group_n_ids"] > 1).sum())},
        {"metric": "canonical_ha1_prescreen_pass", "value": int(canonical_out["ha1_prescreen_pass"].sum())},
        {"metric": "canonical_strict_cell_or_original", "value": int(canonical_out["is_strict_cell_or_orig"].sum())},
        {"metric": "canonical_review_flagged", "value": int(canonical_out["review_flag"].sum())},
    ]
    for p_cls, cnt in sorted(canonical_out["source_passage_class"].value_counts().items()):
        summary_rows.append({"metric": f"canonical_passage_{p_cls}", "value": int(cnt)})
    for tag, cnt in sorted(canonical_out["source_fasta_tag"].value_counts().items()):
        summary_rows.append({"metric": f"canonical_source_fasta_{tag}", "value": int(cnt)})
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False)

    print(f"Combined local GISAID pool: {len(pool)} unique EPI_ISL IDs")
    print(f"Canonical strain keys resolved: {canonical_out['normalized_strain_key'].nunique()} (unique EPI_ISL: {canonical_out['Isolate_Id'].nunique()})")
    print(f"Strict cell/original canonical choices: {int(canonical_out['is_strict_cell_or_orig'].sum())}")
    print(f"By source FASTA: {dict(canonical_out['source_fasta_tag'].value_counts())}")
    print(f"By source passage class: {dict(canonical_out['source_passage_class'].value_counts())}")
    print(f"Canonical table: {canonical_table_path}")
    print(f"Canonical FASTA (keyed by EPI_ISL): {canonical_fasta_path}")


if __name__ == "__main__":
    main()
