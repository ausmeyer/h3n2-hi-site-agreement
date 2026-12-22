#!/usr/bin/env python3
"""Merge sequence sources, align HA proteins, trim signal peptide, and run QC."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from Bio import SeqIO

from common import (
    AMBIGUOUS_AA,
    STANDARD_AA,
    ambiguous_fraction,
    append_qc_log,
    build_alignment_position_map,
    gap_fraction,
    load_config,
    pick_accession_from_header,
    sanitize_sequence,
    sequence_sha256,
    write_fasta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h3n2.json")
    parser.add_argument("--skip-alignment", action="store_true", help="Skip MAFFT and only merge FASTA inputs.")
    return parser.parse_args()


def read_fasta_records(path: Path):
    if not path.exists():
        return []
    return list(SeqIO.parse(str(path), "fasta"))


def pick_best_existing(existing: str, new_seq: str) -> str:
    if len(new_seq) > len(existing):
        return new_seq
    return existing


def trim_by_reference(aligned: dict[str, str], reference: str, signal_len: int) -> tuple[dict[str, str], int]:
    ref_seq = aligned.get(reference)
    if ref_seq is None:
        raise ValueError(f"Reference strain {reference!r} not found in alignment.")

    residue_count = 0
    cut_col = None
    for idx, aa in enumerate(ref_seq):
        if aa != "-":
            residue_count += 1
            if residue_count == signal_len:
                cut_col = idx + 1
                break

    if cut_col is None:
        raise ValueError(
            f"Reference strain has fewer than {signal_len} non-gap residues before trimming point."
        )

    trimmed = {strain: seq[cut_col:] for strain, seq in aligned.items()}
    return trimmed, cut_col


def extract_reference_coding_region(
    trimmed: dict[str, str],
    reference: str,
    mature_len: int,
    preserve_gaps: bool = True,
    gap_fill: str = "X",
) -> tuple[dict[str, str], list[int], dict[str, int], list[int]]:
    ref_seq = trimmed.get(reference)
    if ref_seq is None:
        raise ValueError(f"Reference strain {reference!r} not found in trimmed alignment.")

    ref_cols = [i for i, aa in enumerate(ref_seq) if aa != "-"]
    if len(ref_cols) < mature_len:
        raise ValueError(
            f"Reference has {len(ref_cols)} coding residues after trimming; expected at least {mature_len}."
        )

    coding_cols = ref_cols[:mature_len]
    coding_col_set = set(coding_cols)
    insertion_cols = [i + 1 for i in range(coding_cols[0], coding_cols[-1] + 1) if i not in coding_col_set]

    extracted = {}
    gap_counts = {}
    for strain, seq in trimmed.items():
        chars = [seq[idx] for idx in coding_cols]
        n_gaps = sum(1 for aa in chars if aa == "-")
        if preserve_gaps:
            extracted[strain] = "".join(chars)
        else:
            extracted[strain] = "".join(gap_fill if aa == "-" else aa for aa in chars)
        gap_counts[strain] = n_gaps

    return extracted, coding_cols, gap_counts, insertion_cols


def evaluate_ha1_qc(
    ha1_seq: str,
    max_gap_fraction: float = 0.05,
    max_ambiguous_fraction: float = 0.02,
) -> tuple[bool, float, float, int, int, str]:
    """Enforce Item 06 QC over aligned HA1 columns before any gap recoding."""
    n_gap = ha1_seq.count("-")
    nongap = [c for c in ha1_seq if c != "-"]
    n_ambig = sum(1 for c in nongap if c in AMBIGUOUS_AA or c not in STANDARD_AA)
    g_frac = gap_fraction(ha1_seq)
    a_frac = (n_ambig / len(nongap)) if nongap else 1.0
    reasons = []
    if g_frac > max_gap_fraction:
        reasons.append(f"gap_fraction={g_frac:.4f}>{max_gap_fraction}")
    if a_frac > max_ambiguous_fraction:
        reasons.append(f"ambiguous_fraction={a_frac:.4f}>{max_ambiguous_fraction}")
    return (len(reasons) == 0), g_frac, a_frac, n_gap, n_ambig, ";".join(reasons)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seq_df = pd.read_csv(cfg["seq_path"], sep="\t")
    seq_df["accession"] = seq_df["accession"].astype(str).str.upper().str.split(".").str[0]

    accession_to_strain = dict(zip(seq_df["accession"], seq_df["strain"]))
    known_accessions = set(accession_to_strain)

    genbank_path = Path(cfg["genbank_fasta_path"])
    gisaid_path = Path(cfg["gisaid_fasta_path"])

    source_records = {
        "genbank": read_fasta_records(genbank_path),
        "gisaid": read_fasta_records(gisaid_path),
    }

    strain_to_seq: dict[str, str] = {}
    strain_to_prov: dict[str, dict[str, object]] = {}
    accession_hits = 0
    unmatched_headers = []
    duplicate_strains = 0

    for source_name, records in source_records.items():
        for rec in records:
            header = f"{rec.id} {rec.description}"
            accession = pick_accession_from_header(header, known_accessions)
            if accession is None:
                unmatched_headers.append(f"{source_name}:{rec.description}")
                continue

            strain = accession_to_strain[accession]
            seq = sanitize_sequence(str(rec.seq))
            if not seq:
                continue

            accession_hits += 1
            if strain in strain_to_seq:
                duplicate_strains += 1
                chosen = pick_best_existing(strain_to_seq[strain], seq)
                if chosen != strain_to_seq[strain]:
                    strain_to_seq[strain] = chosen
                    strain_to_prov[strain] = {
                        "strain": strain,
                        "accession": accession,
                        "source_file": source_name,
                        "source_header": rec.description,
                        "raw_length": len(chosen),
                        "raw_sha256": sequence_sha256(chosen),
                    }
            else:
                strain_to_seq[strain] = seq
                strain_to_prov[strain] = {
                    "strain": strain,
                    "accession": accession,
                    "source_file": source_name,
                    "source_header": rec.description,
                    "raw_length": len(seq),
                    "raw_sha256": sequence_sha256(seq),
                }

    merged_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_proteins.fasta"
    write_fasta(strain_to_seq, str(merged_path))

    missing_strains = sorted(set(seq_df["strain"]) - set(strain_to_seq))
    missing_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_missing_sequence_strains.txt"
    with open(missing_path, "w", encoding="utf-8") as f:
        for s in missing_strains:
            f.write(s + "\n")

    if args.skip_alignment:
        lines = [
            f"Merged protein FASTA: {merged_path}",
            f"Sequence table strains: {seq_df['strain'].nunique()}",
            f"Strains with merged sequence: {len(strain_to_seq)}",
            f"Accession-matched FASTA records: {accession_hits}",
            f"Duplicate strain records collapsed: {duplicate_strains}",
            f"Missing strains: {len(missing_strains)} -> {missing_path}",
            f"Unmatched FASTA headers: {len(unmatched_headers)}",
            "Skipped MAFFT/QC by request.",
        ]
        append_qc_log(cfg, "02_merge_and_align", lines)
        print("\n".join(lines))
        return

    if shutil.which("mafft") is None:
        raise RuntimeError("MAFFT not found on PATH. Install MAFFT before running alignment.")

    aligned_raw_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_aligned_raw.fasta"
    with open(aligned_raw_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.run(
            ["mafft", "--auto", str(merged_path)],
            check=True,
            stdout=out_f,
            stderr=subprocess.PIPE,
            text=True,
        )

    aligned = {rec.id: sanitize_sequence(str(rec.seq)) for rec in SeqIO.parse(str(aligned_raw_path), "fasta")}
    trimmed, cut_col = trim_by_reference(
        aligned=aligned,
        reference=cfg["reference_strain"],
        signal_len=int(cfg["signal_peptide_length"]),
    )

    mature_len = int(cfg.get("mature_protein_length", 550))
    ha1_len = int(cfg.get("ha1_length", 328))
    max_gap_frac = float(cfg.get("max_gap_fraction", 0.05))
    max_ambig_frac = float(cfg.get("max_ambiguous_fraction", 0.02))

    # Preserve full mature HA alignment (positions 1-550) WITHOUT recoding gaps to X (Items 05-06).
    full_mature_all, coding_cols, full_gap_counts, full_insertion_cols = extract_reference_coding_region(
        trimmed=trimmed,
        reference=cfg["reference_strain"],
        mature_len=mature_len,
        preserve_gaps=True,
    )
    ha1_all, ha1_cols, ha1_gap_counts, ha1_insertion_cols = extract_reference_coding_region(
        trimmed=trimmed,
        reference=cfg["reference_strain"],
        mature_len=ha1_len,
        preserve_gaps=True,
    )

    full_mature_all_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_full_mature_aligned.fasta"
    write_fasta(full_mature_all, str(full_mature_all_path))

    # Enforce declared Item 06 QC thresholds on the common mature HA1 1-328 region.
    seq_db_map = dict(zip(seq_df["strain"], seq_df["database"]))
    seq_year_map = dict(zip(seq_df["strain"], seq_df["year"]))
    retained_full: dict[str, str] = {}
    retained_ha1: dict[str, str] = {}
    prov_rows = []
    failed_gap_strains = []
    failed_ambig_strains = []
    failed_qc_strains = []

    for strain in sorted(ha1_all.keys()):
        ha1_seq = ha1_all[strain]
        passed, g_frac, a_frac, n_gap, n_ambig, reason = evaluate_ha1_qc(
            ha1_seq,
            max_gap_fraction=max_gap_frac,
            max_ambiguous_fraction=max_ambig_frac,
        )
        if passed:
            retained_full[strain] = full_mature_all[strain]
            retained_ha1[strain] = ha1_seq
        else:
            failed_qc_strains.append(strain)
            if g_frac > max_gap_frac:
                failed_gap_strains.append(strain)
            if a_frac > max_ambig_frac:
                failed_ambig_strains.append(strain)

        pinfo = strain_to_prov.get(strain, {})
        prov_rows.append(
            {
                "strain": strain,
                "accession": pinfo.get("accession", ""),
                "database": seq_db_map.get(strain, ""),
                "year": seq_year_map.get(strain, pd.NA),
                "source_file": pinfo.get("source_file", ""),
                "raw_length": pinfo.get("raw_length", 0),
                "raw_sha256": pinfo.get("raw_sha256", ""),
                "ha1_length": len(ha1_seq),
                "ha1_gap_count": n_gap,
                "ha1_gap_fraction": g_frac,
                "ha1_ambiguous_count": n_ambig,
                "ha1_ambiguous_fraction": a_frac,
                "passed_ha1_qc": passed,
                "qc_fail_reason": reason,
                "ha1_sha256": sequence_sha256(ha1_seq),
            }
        )

    prov_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_sequence_provenance.tsv"
    pd.DataFrame(prov_rows).to_csv(prov_path, sep="\t", index=False)

    aligned_out_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_aligned.fasta"
    write_fasta(retained_full, str(aligned_out_path))

    ha1_out_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA1_aligned.fasta"
    write_fasta(retained_ha1, str(ha1_out_path))

    if cfg["reference_strain"] not in retained_ha1:
        raise RuntimeError("Reference strain missing from QC-passing HA1 alignment.")

    trimmed_alignment_len = len(next(iter(retained_full.values()))) if retained_full else 0

    position_map = build_alignment_position_map(
        retained_full[cfg["reference_strain"]],
        ha1_length=ha1_len,
    )
    position_map_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_alignment_position_map.csv"
    position_map.to_csv(position_map_path, index=False)

    mature_map_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_mature_position_map.csv"
    position_map[position_map["mature_position"].notna()].to_csv(mature_map_path, index=False)

    ha1_map_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_ha1_position_map.csv"
    position_map[
        position_map["mature_position"].notna() & (position_map["mature_position"] <= ha1_len)
    ].to_csv(ha1_map_path, index=False)

    metadata_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_alignment_metadata.json"
    metadata = {
        "subtype": cfg["subtype"],
        "merged_fasta": str(merged_path),
        "aligned_raw_fasta": str(aligned_raw_path),
        "full_mature_aligned_fasta": str(full_mature_all_path),
        "aligned_qc_fasta": str(aligned_out_path),
        "aligned_ha1_qc_fasta": str(ha1_out_path),
        "sequence_provenance_tsv": str(prov_path),
        "reference_strain": cfg["reference_strain"],
        "signal_peptide_length": int(cfg["signal_peptide_length"]),
        "signal_trim_column_in_raw_alignment": cut_col,
        "reference_coding_columns_in_trimmed_alignment": [int(x) + 1 for x in coding_cols],
        "reference_ha1_columns_in_trimmed_alignment": [int(x) + 1 for x in ha1_cols],
        "ha1_insertion_columns_excluded": ha1_insertion_cols,
        "full_mature_insertion_columns_excluded": full_insertion_cols,
        "trimmed_alignment_length": trimmed_alignment_len,
        "ha1_length": ha1_len,
        "max_gap_fraction": max_gap_frac,
        "max_ambiguous_fraction": max_ambig_frac,
        "strains_before_qc": len(trimmed),
        "strains_after_qc": len(retained_ha1),
        "strains_failed_qc": len(failed_qc_strains),
        "strains_failed_gap_qc": len(failed_gap_strains),
        "strains_failed_ambiguous_qc": len(failed_ambig_strains),
        "failed_qc_strain_list": failed_qc_strains,
        "alignment_position_map": str(position_map_path),
        "mature_position_map": str(mature_map_path),
        "ha1_position_map": str(ha1_map_path),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    lines = [
        f"Merged protein FASTA: {merged_path}",
        f"Sequence table strains: {seq_df['strain'].nunique()}",
        f"Strains with merged sequence: {len(strain_to_seq)}",
        f"Accession-matched FASTA records: {accession_hits}",
        f"Duplicate strain records collapsed: {duplicate_strains}",
        f"Missing strains from sequence table: {len(missing_strains)} -> {missing_path}",
        f"Unmatched FASTA headers: {len(unmatched_headers)}",
        f"MAFFT output: {aligned_raw_path}",
        f"Full mature HA alignment preserved (gaps kept as '-'): {full_mature_all_path}",
        f"Signal peptide trimmed using reference {cfg['reference_strain']} at raw column {cut_col}",
        f"Reference mature HA columns: {len(coding_cols)}; HA1 columns: {len(ha1_cols)}",
        f"Insertion columns outside reference HA1 1-{ha1_len}: {len(ha1_insertion_cols)}",
        f"Item 06 HA1 QC cutoffs: gap_fraction <= {max_gap_frac}, ambiguous_fraction <= {max_ambig_frac}",
        f"Strains failed HA1 QC: {len(failed_qc_strains)} (gap={len(failed_gap_strains)}, ambig={len(failed_ambig_strains)}) -> {failed_qc_strains}",
        f"Final QC-passing sequences retained: {len(retained_ha1)} -> {ha1_out_path}",
        f"Sequence provenance table: {prov_path}",
        f"Alignment position map: {position_map_path}",
        f"Mature position map: {mature_map_path}",
        f"HA1 position map: {ha1_map_path}",
        f"Alignment metadata: {metadata_path}",
    ]
    append_qc_log(cfg, "02_merge_and_align", lines)
    print("\n".join(lines))
    if proc.stderr:
        print("MAFFT log:\n" + proc.stderr.strip())


if __name__ == "__main__":
    main()
