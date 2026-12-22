#!/usr/bin/env python3
"""Align full raw WIC HA proteins to A/HongKong/1/1968 before extracting HA1 1-328 and enforcing QC (Items 04-06)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from common import (
    AMBIGUOUS_AA,
    STANDARD_AA,
    append_qc_log,
    build_alignment_position_map,
    gap_fraction,
    load_config,
    read_fasta,
    sanitize_sequence,
    sequence_sha256,
    write_fasta,
)

REF_HELPER_ID = "REF_A_HONGKONG_1_1968"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="H3N2-WIC/config/wic_ha1_model.json")
    return parser.parse_args()


def load_mature_ha_reference(cfg: dict) -> tuple[str, str]:
    """Load the full-length A/HongKong/1/1968 reference protein (AF348179, 566 aa)."""
    ref_fasta = Path(cfg.get("reference_fasta_path", "H3N2/genbank_sequences.fasta"))
    ref_acc = str(cfg.get("reference_accession", "AF348179"))
    if not ref_fasta.exists():
        raise FileNotFoundError(f"Mature HA reference FASTA not found: {ref_fasta}")
    recs = read_fasta(str(ref_fasta))
    if ref_acc not in recs:
        raise KeyError(f"Reference accession {ref_acc!r} not found in {ref_fasta}")
    return REF_HELPER_ID, sanitize_sequence(recs[ref_acc])


def extract_reference_ha1_from_alignment(
    aligned: dict[str, str],
    reference_id: str,
    signal_len: int = 16,
    ha1_len: int = 328,
    max_gap_fraction: float = 0.05,
    max_ambiguous_fraction: float = 0.02,
) -> tuple[dict[str, str], pd.DataFrame, list[int], list[int], int]:
    """Project aligned sequences onto reference mature HA1 1-328 columns and apply Item 06 QC.

    Gaps are preserved as '-' (never recoded to 'X'). Reference sequence is retained
    under `reference_id` in the returned QC-passing alignment so downstream feature
    builders share exact 1-328 coordinates with Neher/Bedford.
    """
    if reference_id not in aligned:
        raise ValueError(f"Reference sequence {reference_id!r} not found in alignment.")
    ref_seq = aligned[reference_id]

    nongap_cols = [i for i, aa in enumerate(ref_seq) if aa != "-"]
    if len(nongap_cols) < signal_len + ha1_len:
        raise ValueError(
            f"Reference {reference_id!r} has only {len(nongap_cols)} non-gap residues; "
            f"expected at least {signal_len + ha1_len}."
        )

    cut_col = nongap_cols[signal_len - 1] + 1 if signal_len > 0 else 0
    ha1_cols = nongap_cols[signal_len : signal_len + ha1_len]
    ha1_col_set = set(ha1_cols)
    insertion_cols = [i + 1 for i in range(ha1_cols[0], ha1_cols[-1] + 1) if i not in ha1_col_set]

    retained: dict[str, str] = {}
    summary_rows: list[dict[str, object]] = []

    for seq_id, full_aln_seq in aligned.items():
        ha1_seq = "".join(full_aln_seq[c] for c in ha1_cols)
        n_gap = ha1_seq.count("-")
        nongap = [c for c in ha1_seq if c != "-"]
        n_ambig = sum(1 for c in nongap if c in AMBIGUOUS_AA or c not in STANDARD_AA)
        g_frac = gap_fraction(ha1_seq)
        a_frac = (n_ambig / float(len(nongap))) if nongap else 1.0

        reasons = []
        if g_frac > max_gap_fraction:
            reasons.append(f"gap_fraction={g_frac:.4f}>{max_gap_fraction}")
        if a_frac > max_ambiguous_fraction:
            reasons.append(f"ambiguous_fraction={a_frac:.4f}>{max_ambiguous_fraction}")
        passed = len(reasons) == 0

        if passed or seq_id == reference_id:
            retained[seq_id] = ha1_seq

        if seq_id == reference_id:
            continue

        # First non-gap column in full alignment where this sequence aligns within HA1
        first_ha1_idx = next((idx + 1 for idx, ch in enumerate(ha1_seq) if ch != "-"), None)
        last_ha1_idx = next((idx + 1 for idx in range(len(ha1_seq) - 1, -1, -1) if ha1_seq[idx] != "-"), None)
        summary_rows.append(
            {
                "sequence_id": seq_id,
                "aligned_input_ungapped_length": len(full_aln_seq.replace("-", "")),
                "ha1_first_called_pos": first_ha1_idx if first_ha1_idx is not None else pd.NA,
                "ha1_last_called_pos": last_ha1_idx if last_ha1_idx is not None else pd.NA,
                "ha1_length": len(ha1_seq),
                "ha1_gap_count": n_gap,
                "ha1_gap_fraction": g_frac,
                "ha1_ambiguous_count": n_ambig,
                "ha1_ambiguous_fraction": a_frac,
                "passed_ha1_qc": passed,
                "qc_fail_reason": ";".join(reasons),
                "ha1_sha256": sequence_sha256(ha1_seq),
            }
        )

    return retained, pd.DataFrame(summary_rows), ha1_cols, insertion_cols, cut_col


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seq_map = read_fasta(cfg["final_fasta_path"])
    if not seq_map:
        raise ValueError(f"No sequences found in {cfg['final_fasta_path']}")

    signal_len = int(cfg.get("signal_peptide_length", 16))
    ha1_len = int(cfg.get("ha1_length", 328))
    max_gap_frac = float(cfg.get("max_gap_fraction", 0.05))
    max_ambig_frac = float(cfg.get("max_ambiguous_fraction", 0.02))

    ref_id, ref_seq = load_mature_ha_reference(cfg)
    if ref_id in seq_map:
        raise RuntimeError(f"Reserved reference id {ref_id} collides with input FASTA.")

    # Align intact full-length and partial input proteins directly against A/HongKong/1/1968
    # BEFORE locating mature start or applying any trimming (Item 04).
    unaligned_records: dict[str, str] = {ref_id: ref_seq}
    for seq_id, seq in seq_map.items():
        clean = sanitize_sequence(seq)
        if clean:
            unaligned_records[seq_id] = clean

    unaligned_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_full_unaligned.fasta"
    write_fasta(unaligned_records, str(unaligned_path))

    if shutil.which("mafft") is None:
        raise RuntimeError("MAFFT not found on PATH. Install MAFFT before running WIC HA1 alignment.")

    aligned_full_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_full_aligned.fasta"
    with open(aligned_full_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.run(
            ["mafft", "--auto", "--thread", "4", str(unaligned_path)],
            check=True,
            stdout=out_f,
            stderr=subprocess.PIPE,
            text=True,
        )

    aligned_full = read_fasta(str(aligned_full_path))
    retained_ha1, extraction_df, ha1_cols, insertion_cols, cut_col = extract_reference_ha1_from_alignment(
        aligned=aligned_full,
        reference_id=ref_id,
        signal_len=signal_len,
        ha1_len=ha1_len,
        max_gap_fraction=max_gap_frac,
        max_ambiguous_fraction=max_ambig_frac,
    )

    extraction_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_ha1_extraction_summary.tsv"
    extraction_df.to_csv(extraction_out, sep="\t", index=False)

    aligned_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA1_aligned.fasta"
    write_fasta(retained_ha1, str(aligned_out))

    position_map = build_alignment_position_map(
        ref_seq=retained_ha1[ref_id],
        ha1_length=ha1_len,
    )
    position_map = position_map[position_map["mature_position"].notna()].copy()
    position_map = position_map[position_map["mature_position"] <= ha1_len].copy()
    position_map_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_ha1_position_map.csv"
    position_map.to_csv(position_map_out, index=False)

    n_input = len(seq_map)
    n_passed = int(extraction_df["passed_ha1_qc"].sum())
    n_failed = n_input - n_passed
    n_failed_gap = int((extraction_df["ha1_gap_fraction"] > max_gap_frac).sum())
    n_failed_ambig = int((extraction_df["ha1_ambiguous_fraction"] > max_ambig_frac).sum())

    metadata = {
        "subtype": cfg["subtype"],
        "input_fasta": cfg["final_fasta_path"],
        "unaligned_full_fasta": str(unaligned_path),
        "aligned_full_fasta": str(aligned_full_path),
        "aligned_ha1_fasta": str(aligned_out),
        "reference_sequence_id": ref_id,
        "reference_strain_name": "A/HongKong/1/1968",
        "reference_accession": str(cfg.get("reference_accession", "AF348179")),
        "signal_peptide_length": signal_len,
        "signal_trim_column_in_full_alignment": cut_col,
        "ha1_length": ha1_len,
        "reference_ha1_columns_in_full_alignment": [int(c) + 1 for c in ha1_cols],
        "ha1_insertion_columns_excluded": insertion_cols,
        "max_gap_fraction": max_gap_frac,
        "max_ambiguous_fraction": max_ambig_frac,
        "n_input_sequences": n_input,
        "n_retained_ha1_sequences": n_passed,
        "n_failed_ha1_qc": n_failed,
        "n_failed_gap_qc": n_failed_gap,
        "n_failed_ambig_qc": n_failed_ambig,
        "extraction_summary_path": str(extraction_out),
        "position_map_path": str(position_map_out),
    }
    metadata_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_ha1_alignment_metadata.json"
    with open(metadata_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    lines = [
        f"Input final FASTA sequences (aligned intact without pre-trimming): {n_input}",
        f"Common mature HA reference: A/HongKong/1/1968 ({cfg.get('reference_accession', 'AF348179')}, id={ref_id})",
        f"Full protein alignment preserved: {aligned_full_path}",
        f"Signal peptide trimmed at full-alignment column {cut_col}; mature HA1 positions 1-{ha1_len} extracted",
        f"Insertion columns outside reference HA1 1-{ha1_len}: {len(insertion_cols)}",
        f"Item 06 HA1 QC cutoffs: gap_fraction <= {max_gap_frac}, ambiguous_fraction <= {max_ambig_frac}",
        f"Retained QC-passing WIC HA1 sequences: {n_passed}/{n_input} (failed={n_failed}: gap={n_failed_gap}, ambig={n_failed_ambig})",
        f"Aligned HA1 FASTA: {aligned_out}",
        f"HA1 extraction summary: {extraction_out}",
        f"HA1 position map: {position_map_out}",
        f"Alignment metadata: {metadata_out}",
    ]
    append_qc_log(cfg, "24_prepare_wic_ha1_alignment", lines)
    print("\n".join(lines))
    if proc.stderr:
        print("MAFFT log (tail):\n" + "\n".join(proc.stderr.strip().splitlines()[-10:]))


if __name__ == "__main__":
    main()
