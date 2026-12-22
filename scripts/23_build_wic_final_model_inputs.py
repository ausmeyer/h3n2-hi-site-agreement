#!/usr/bin/env python3
"""Build final WIC modeling inputs with checksum-verified accessions and separate assay/source passage (Items 02, 03, 08)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common import extract_accession_candidates, read_fasta, read_fasta_full, sequence_sha256, write_fasta
from wic_name_utils import canonical_strain, normalize_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hi-path",
        default="H3N2-WIC/data/raw/WIC-HI-H3N2.csv",
        help="Input WIC HI table.",
    )
    parser.add_argument(
        "--manifest",
        default="H3N2-WIC/manifests/H3N2_WIC_seq_manifest_gisaidfill.tsv",
        help="WIC sequence manifest after repo + GISAID matching.",
    )
    parser.add_argument(
        "--canonical-table",
        default="H3N2-WIC/metadata/H3N2_WIC_gisaid_canonical_isolates.tsv",
        help="Canonical GISAID isolate table keyed by normalized_strain_key (from Stage 22).",
    )
    parser.add_argument(
        "--repo-fasta",
        default="H3N2-WIC/data/intermediate/H3N2_WIC_repo_matched_ha1.fasta",
        help="Repo-matched HA1 FASTA.",
    )
    parser.add_argument(
        "--gisaid-fasta",
        default="H3N2-WIC/data/intermediate/H3N2_WIC_gisaid_canonical_ha.fasta",
        help="Canonical GISAID FASTA keyed by whitespace-free EPI_ISL isolate ID (from Stage 22).",
    )
    parser.add_argument(
        "--public-fasta",
        default="H3N2-WIC/genbank_sequences.fasta",
        help="Optional local public-repository FASTA.",
    )
    parser.add_argument(
        "--output-hi",
        default="H3N2-WIC/data/final/H3N2_WIC_HI_data_final.tsv",
        help="Final sequence-matched HI table with separate assay and source passage columns.",
    )
    parser.add_argument(
        "--output-manifest",
        default="H3N2-WIC/data/final/H3N2_WIC_seq_data_final.tsv",
        help="Final verified sequence manifest.",
    )
    parser.add_argument(
        "--output-fasta",
        default="H3N2-WIC/data/final/H3N2_WIC_sequences_final.fasta",
        help="Final FASTA keyed by verified isolate_id.",
    )
    parser.add_argument(
        "--summary",
        default="H3N2-WIC/output/H3N2_WIC_final_input_summary.tsv",
        help="Summary TSV for final modeling inputs.",
    )
    parser.add_argument(
        "--flow-json",
        default="H3N2-WIC/output/H3N2_WIC_sequence_match_flow.json",
        help="Machine-readable matching flow summary for Table S3 (Item 09).",
    )
    return parser.parse_args()


def load_optional_fasta(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return read_fasta(str(path))


def load_repo_fasta_by_norm_key(path: Path) -> dict[str, tuple[str, str]]:
    """Read repo HA1 FASTA preserving full headers and index by normalized strain key."""
    if not path.exists():
        return {}
    out: dict[str, tuple[str, str]] = {}
    for header, seq in read_fasta_full(str(path)):
        key = normalize_key(canonical_strain(header))
        if key and key not in out:
            out[key] = (header, seq)
    return out


def build_accession_lookup(records: dict[str, str]) -> dict[str, dict[str, str]]:
    lookup = {}
    for header, seq in records.items():
        for accession in extract_accession_candidates(header):
            if accession not in lookup:
                lookup[accession] = {"header": header, "sequence": seq}
    return lookup


def bool_value(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def is_decorated_strain(name: object) -> bool:
    s = "" if pd.isna(name) else str(name)
    return ("@" in s) or ("#" in s)


def infer_year_from_row(row: dict[str, object]):
    value = row.get("year", pd.NA)
    if not pd.isna(value):
        try:
            return int(float(value))
        except Exception:
            pass
    cdate = str(row.get("Collection_Date", "") or "")
    if len(cdate) >= 4 and cdate[:4].isdigit():
        return int(cdate[:4])
    strain = str(row.get("strain", "") or "")
    parts = [p for p in canonical_strain(strain).split("/") if p]
    if parts and parts[-1].isdigit():
        yr = int(parts[-1])
        if 1900 <= yr <= 2030:
            return yr
    return pd.NA


def build_resolved_catalog(
    manifest: pd.DataFrame,
    canonical_df: pd.DataFrame,
    gisaid_fasta: dict[str, str],
    repo_by_key: dict[str, tuple[str, str]],
    public_lookup: dict[str, dict[str, str]],
) -> tuple[dict[str, dict[str, object]], dict[str, int]]:
    """Resolve one checksum-verified sequence record per normalized_strain_key.

    Selection rule (Items 02, 03, 08):
      1. If a QC-prescreened strict cell/original GISAID record exists in canonical_df -> select it
         (replaces unannotated Harvey sequences and catches egg-adapted Harvey sequences).
      2. Else if a non-strict GISAID record exists AND no Harvey repo record exists -> select GISAID
         (carrying its exact source_passage_class for unfiltered sensitivity; excluded under Item 08).
      3. Else if a Harvey repo HA1 sequence exists -> select PAPER_REPO_HA1 with explicit
         source_passage_class='unknown_unannotated_repo' (kept for unfiltered sensitivity; excluded under Item 08).
      4. Else if a GISAID record exists (even if non-strict) -> select it.
      5. Else if NCBI/IRD public sequence exists -> select it.
    """
    canon_by_key = {str(r["normalized_strain_key"]): r for r in canonical_df.to_dict("records")}

    # Collapse manifest metadata by normalized_strain_key
    manifest_by_key: dict[str, dict[str, object]] = {}
    gisaid_marked_keys: set[str] = set()
    for row in manifest.to_dict("records"):
        st = str(row["strain"])
        k = normalize_key(canonical_strain(st))
        if not k:
            continue
        if bool_value(row.get("gisaid_matched")):
            gisaid_marked_keys.add(k)
        existing = manifest_by_key.get(k)
        is_dec = bool_value(row.get("decorated_name"))
        meas = float(row.get("total_measurement_count", 0) or 0)
        if existing is None:
            manifest_by_key[k] = {**row, "_is_dec": is_dec, "_meas": meas}
        else:
            # Prefer undecorated, higher measurement count representative metadata row
            if (int(is_dec), -meas, st) < (int(existing["_is_dec"]), -float(existing["_meas"]), str(existing["strain"])):
                manifest_by_key[k] = {**row, "_is_dec": is_dec, "_meas": meas}

    all_keys = sorted(set(manifest_by_key) | set(canon_by_key) | set(repo_by_key))
    chosen_by_key: dict[str, dict[str, object]] = {}
    stats = {
        "gisaid_marked_keys": len(gisaid_marked_keys),
        "gisaid_marked_keys_resolved": 0,
        "harvey_upgraded_to_strict_gisaid": 0,
        "gisaid_strict_cell_or_orig": 0,
        "gisaid_other_passage": 0,
        "repo_only_unannotated": 0,
        "public_fallback": 0,
    }

    for k in all_keys:
        mrow = manifest_by_key.get(k, {})
        crow = canon_by_key.get(k)
        rpair = repo_by_key.get(k)

        chosen = None
        has_strict_gisaid = (
            crow is not None
            and bool(crow.get("is_strict_cell_or_orig", False))
            and str(crow["Isolate_Id"]) in gisaid_fasta
        )
        has_any_gisaid = crow is not None and str(crow["Isolate_Id"]) in gisaid_fasta

        if has_strict_gisaid:
            iso_id = str(crow["Isolate_Id"])
            seq = gisaid_fasta[iso_id]
            sha = sequence_sha256(seq)
            if sha != str(crow["sequence_sha256"]):
                raise RuntimeError(
                    f"Checksum mismatch for {iso_id}: canonical table has {crow['sequence_sha256']}, FASTA has {sha}"
                )
            if rpair is not None:
                stats["harvey_upgraded_to_strict_gisaid"] += 1
            stats["gisaid_strict_cell_or_orig"] += 1
            chosen = {
                "normalized_strain_key": k,
                "strain": str(mrow.get("strain") or crow["query_strain"]),
                "year": infer_year_from_row({**mrow, **crow}),
                "isolate_id": iso_id,
                "gisaid_selected_isolate_id": iso_id,
                "sequence_source": "GISAID",
                "source_fasta_tag": str(crow["source_fasta_tag"]),
                "source_fasta_header": str(crow["header_raw"]),
                "source_passage_raw": str(crow["source_passage_raw"]),
                "source_passage_class": str(crow["source_passage_class"]),
                "source_passage_detail": str(crow["source_passage_detail"]),
                "selection_reason": str(crow["selection_reason"]),
                "selection_review_flag": bool_value(crow.get("review_flag")),
                "sequence": seq,
                "sequence_length": len(seq),
                "sequence_sha256": sha,
                "had_harvey_repo_entry": rpair is not None,
            }
        elif rpair is not None and not (has_any_gisaid and bool(crow.get("ha1_prescreen_pass", False))):
            repo_header, seq = rpair
            iso_id = str(mrow.get("accession", "")).strip()
            if not iso_id or iso_id in {"nan", "<NA>"} or iso_id.startswith("EPI_ISL_"):
                iso_id = f"REPO_{k}"
            stats["repo_only_unannotated"] += 1
            chosen = {
                "normalized_strain_key": k,
                "strain": str(mrow.get("strain") or repo_header),
                "year": infer_year_from_row(mrow),
                "isolate_id": iso_id,
                "gisaid_selected_isolate_id": "",
                "sequence_source": "PAPER_REPO_HA1",
                "source_fasta_tag": "harvey_repo",
                "source_fasta_header": repo_header,
                "source_passage_raw": "",
                "source_passage_class": "unknown_unannotated_repo",
                "source_passage_detail": "harvey_repo_no_passage_metadata",
                "selection_reason": "harvey_repo_fallback",
                "selection_review_flag": False,
                "sequence": seq,
                "sequence_length": len(seq),
                "sequence_sha256": sequence_sha256(seq),
                "had_harvey_repo_entry": True,
            }
        elif has_any_gisaid:
            iso_id = str(crow["Isolate_Id"])
            seq = gisaid_fasta[iso_id]
            sha = sequence_sha256(seq)
            if sha != str(crow["sequence_sha256"]):
                raise RuntimeError(
                    f"Checksum mismatch for {iso_id}: canonical table has {crow['sequence_sha256']}, FASTA has {sha}"
                )
            stats["gisaid_other_passage"] += 1
            chosen = {
                "normalized_strain_key": k,
                "strain": str(mrow.get("strain") or crow["query_strain"]),
                "year": infer_year_from_row({**mrow, **crow}),
                "isolate_id": iso_id,
                "gisaid_selected_isolate_id": iso_id,
                "sequence_source": "GISAID",
                "source_fasta_tag": str(crow["source_fasta_tag"]),
                "source_fasta_header": str(crow["header_raw"]),
                "source_passage_raw": str(crow["source_passage_raw"]),
                "source_passage_class": str(crow["source_passage_class"]),
                "source_passage_detail": str(crow["source_passage_detail"]),
                "selection_reason": str(crow["selection_reason"]),
                "selection_review_flag": bool_value(crow.get("review_flag")),
                "sequence": seq,
                "sequence_length": len(seq),
                "sequence_sha256": sha,
                "had_harvey_repo_entry": rpair is not None,
            }
        elif str(mrow.get("database", "")).strip() in {"NCBI", "IRD"}:
            acc = str(mrow.get("accession", "")).strip()
            pub = public_lookup.get(acc)
            if pub is not None:
                seq = pub["sequence"]
                stats["public_fallback"] += 1
                chosen = {
                    "normalized_strain_key": k,
                    "strain": str(mrow["strain"]),
                    "year": infer_year_from_row(mrow),
                    "isolate_id": acc,
                    "gisaid_selected_isolate_id": "",
                    "sequence_source": str(mrow.get("database", "")).strip(),
                    "source_fasta_tag": "public_fasta",
                    "source_fasta_header": pub["header"],
                    "source_passage_raw": "",
                    "source_passage_class": "unknown_public",
                    "source_passage_detail": "public_fasta_no_passage_metadata",
                    "selection_reason": "public_accession_fallback",
                    "selection_review_flag": False,
                    "sequence": seq,
                    "sequence_length": len(seq),
                    "sequence_sha256": sequence_sha256(seq),
                    "had_harvey_repo_entry": False,
                }

        if chosen is not None:
            chosen_by_key[k] = chosen
            if k in gisaid_marked_keys:
                stats["gisaid_marked_keys_resolved"] += 1

    # Item 02 invariant: zero silent drops among manifest rows marked gisaid_matched!
    missing_gisaid_marked = sorted(gisaid_marked_keys - set(chosen_by_key))
    if missing_gisaid_marked:
        raise RuntimeError(
            f"Item 02 invariant violated: {len(missing_gisaid_marked)} gisaid_matched strain keys failed to resolve: "
            f"{missing_gisaid_marked[:10]}"
        )

    return chosen_by_key, stats


def main() -> None:
    args = parse_args()

    hi = pd.read_csv(args.hi_path)
    manifest = pd.read_csv(args.manifest, sep="\t", low_memory=False)
    canonical_df = pd.read_csv(args.canonical_table, sep="\t", low_memory=False)
    gisaid_fasta = read_fasta(args.gisaid_fasta)
    repo_by_key = load_repo_fasta_by_norm_key(Path(args.repo_fasta))
    public_lookup = build_accession_lookup(load_optional_fasta(Path(args.public_fasta)))

    chosen_by_key, catalog_stats = build_resolved_catalog(
        manifest=manifest,
        canonical_df=canonical_df,
        gisaid_fasta=gisaid_fasta,
        repo_by_key=repo_by_key,
        public_lookup=public_lookup,
    )
    if not chosen_by_key:
        raise RuntimeError("No locally available WIC sequences were resolved.")

    retained_rows = []
    n_unmatched_virus_only = 0
    n_unmatched_serum_only = 0
    n_unmatched_both = 0

    for row in hi.to_dict("records"):
        v_raw = row["virus"]
        s_raw = row["reference"]
        virus_key = normalize_key(canonical_strain(v_raw))
        serum_key = normalize_key(canonical_strain(s_raw))
        virus_meta = chosen_by_key.get(virus_key)
        serum_meta = chosen_by_key.get(serum_key)
        if virus_meta is None or serum_meta is None:
            if virus_meta is None and serum_meta is None:
                n_unmatched_both += 1
            elif virus_meta is None:
                n_unmatched_virus_only += 1
            else:
                n_unmatched_serum_only += 1
            continue

        retained_rows.append(
            {
                "virusIsolate": v_raw,
                "virusStrain": v_raw,
                "virusNormKey": virus_key,
                "virusYear": virus_meta["year"],
                "serumIsolate": s_raw,
                "serumStrain": s_raw,
                "serumNormKey": serum_key,
                "serumYear": serum_meta["year"],
                "titer": row["titre"],
                "source": "WIC",
                "virus_passage": row["virus_passage"],
                "reference_passage": row["reference_passage"],
                "antiserum": row["antiserum"],
                "RBC": row["RBC"],
                "date": row["date"],
                "pair": row["pair"],
                "pair_strict": row["pair_strict"],
                "virusSequenceId": virus_meta["isolate_id"],
                "serumSequenceId": serum_meta["isolate_id"],
                "virusSequenceSource": virus_meta["sequence_source"],
                "serumSequenceSource": serum_meta["sequence_source"],
                "virusSourceFastaTag": virus_meta["source_fasta_tag"],
                "serumSourceFastaTag": serum_meta["source_fasta_tag"],
                "virusSequenceLength": int(virus_meta["sequence_length"]),
                "serumSequenceLength": int(serum_meta["sequence_length"]),
                "virusSequenceSha256": virus_meta["sequence_sha256"],
                "serumSequenceSha256": serum_meta["sequence_sha256"],
                "virusSourcePassageRaw": virus_meta["source_passage_raw"],
                "virusSourcePassageClass": virus_meta["source_passage_class"],
                "virusSourcePassageDetail": virus_meta["source_passage_detail"],
                "serumSourcePassageRaw": serum_meta["source_passage_raw"],
                "serumSourcePassageClass": serum_meta["source_passage_class"],
                "serumSourcePassageDetail": serum_meta["source_passage_detail"],
                "virusIsDecorated": is_decorated_strain(v_raw),
                "serumIsDecorated": is_decorated_strain(s_raw),
                "virusSelectionReviewFlag": bool(virus_meta["selection_review_flag"]),
                "serumSelectionReviewFlag": bool(serum_meta["selection_review_flag"]),
            }
        )

    final_hi = pd.DataFrame(retained_rows)
    if final_hi.empty:
        raise RuntimeError("No HI rows retained after requiring sequences for both virus and serum strains.")

    used_keys = set(final_hi["virusNormKey"]) | set(final_hi["serumNormKey"])

    used_manifest_rows = []
    final_fasta_records: dict[str, str] = {}
    id_to_keys: dict[str, list[str]] = {}
    for key in sorted(used_keys):
        meta = chosen_by_key[key]
        used_manifest_rows.append({k: v for k, v in meta.items() if k != "sequence"})
        isolate_id = str(meta["isolate_id"])
        seq = str(meta["sequence"])
        if isolate_id in final_fasta_records and final_fasta_records[isolate_id] != seq:
            raise RuntimeError(f"Sequence ID {isolate_id} maps to conflicting sequences.")
        final_fasta_records[isolate_id] = seq
        id_to_keys.setdefault(isolate_id, []).append(key)

    # Verify Item 03 checksum parity on every written record!
    for rec in used_manifest_rows:
        iid = str(rec["isolate_id"])
        actual_sha = sequence_sha256(final_fasta_records[iid])
        if actual_sha != str(rec["sequence_sha256"]):
            raise RuntimeError(f"Final FASTA checksum mismatch for {iid}")
        if rec["sequence_source"] == "GISAID" and iid != str(rec["gisaid_selected_isolate_id"]):
            raise RuntimeError(f"Item 03 mismatch: isolate_id={iid} != gisaid_selected_isolate_id={rec['gisaid_selected_isolate_id']}")

    shared_id_merges = {iid: ks for iid, ks in id_to_keys.items() if len(ks) > 1}

    final_manifest = pd.DataFrame(used_manifest_rows).sort_values(["sequence_source", "strain"]).reset_index(drop=True)

    output_hi_path = Path(args.output_hi)
    output_manifest_path = Path(args.output_manifest)
    output_fasta_path = Path(args.output_fasta)
    summary_path = Path(args.summary)
    flow_path = Path(args.flow_json)
    for p in (output_hi_path, output_manifest_path, output_fasta_path, summary_path, flow_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    final_hi.to_csv(output_hi_path, sep="\t", index=False)
    final_manifest.to_csv(output_manifest_path, sep="\t", index=False)
    write_fasta(final_fasta_records, str(output_fasta_path))

    flow = {
        "raw_hi_rows": int(len(hi)),
        "raw_unique_virus_strains": int(hi["virus"].nunique()),
        "raw_unique_reference_strains": int(hi["reference"].nunique()),
        "matched_both_sides_rows": int(len(final_hi)),
        "unmatched_virus_only_rows": int(n_unmatched_virus_only),
        "unmatched_reference_only_rows": int(n_unmatched_serum_only),
        "unmatched_both_sides_rows": int(n_unmatched_both),
        "matched_unique_virus_strains": int(final_hi["virusStrain"].nunique()),
        "matched_unique_reference_strains": int(final_hi["serumStrain"].nunique()),
        "matched_unique_sequence_ids": int(len(final_fasta_records)),
        "matched_manifest_rows_by_source": {
            str(k): int(v) for k, v in final_manifest["sequence_source"].value_counts().items()
        },
        "matched_manifest_rows_by_source_passage": {
            str(k): int(v) for k, v in final_manifest["source_passage_class"].value_counts().items()
        },
        "shared_isolate_id_merges": shared_id_merges,
        "catalog_stats": catalog_stats,
    }
    flow_path.write_text(json.dumps(flow, indent=2), encoding="utf-8")

    summary = pd.DataFrame(
        [
            {"metric": "input_hi_rows", "value": int(len(hi))},
            {"metric": "retained_hi_rows", "value": int(len(final_hi))},
            {"metric": "retained_fraction", "value": float(len(final_hi) / len(hi))},
            {"metric": "retained_unique_virus_strains", "value": int(final_hi["virusStrain"].nunique())},
            {"metric": "retained_unique_serum_strains", "value": int(final_hi["serumStrain"].nunique())},
            {"metric": "retained_unique_sequence_manifest_rows", "value": int(len(final_manifest))},
            {"metric": "retained_unique_fasta_ids", "value": int(len(final_fasta_records))},
            {"metric": "shared_isolate_id_merges_count", "value": int(len(shared_id_merges))},
            {"metric": "manifest_rows_gisaid", "value": int((final_manifest["sequence_source"] == "GISAID").sum())},
            {"metric": "manifest_rows_paper_repo", "value": int((final_manifest["sequence_source"] == "PAPER_REPO_HA1").sum())},
            {"metric": "manifest_rows_ird", "value": int((final_manifest["sequence_source"] == "IRD").sum())},
            {"metric": "manifest_rows_ncbi", "value": int((final_manifest["sequence_source"] == "NCBI").sum())},
        ]
    )
    summary.to_csv(summary_path, sep="\t", index=False)

    print(f"Final HI table: {output_hi_path}")
    print(f"Final sequence manifest: {output_manifest_path}")
    print(f"Final FASTA: {output_fasta_path}")
    print(f"Retained HI rows: {len(final_hi)} / {len(hi)} ({100.0 * len(final_hi) / len(hi):.2f}%)")
    print(f"Retained unique sequence IDs: {len(final_fasta_records)} (shared ID merges: {len(shared_id_merges)})")
    print(f"By source: {flow['matched_manifest_rows_by_source']}")
    print(f"By source passage: {flow['matched_manifest_rows_by_source_passage']}")
    if shared_id_merges:
        print(f"Shared isolate ID merges: {shared_id_merges}")


if __name__ == "__main__":
    main()
