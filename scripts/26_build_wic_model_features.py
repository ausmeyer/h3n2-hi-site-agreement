#!/usr/bin/env python3
"""Build HA1 feature matrices for WIC LightGBM modeling with side-aware NaN missingness (Items 05, 07, 12)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    append_qc_log,
    compute_patristic_distances,
    get_distance_feature_cols,
    load_config,
    read_fasta,
)
from importlib import util as importlib_util


def _load_encode_sequence_features():
    mod_path = Path(__file__).resolve().parent / "05_build_features.py"
    spec = importlib_util.spec_from_file_location("stage05_features", mod_path)
    mod = importlib_util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.encode_sequence_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="H3N2-WIC/config/wic_ha1_model.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    encode_sequence_features = _load_encode_sequence_features()

    titers_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_matched_titers.tsv"
    aligned_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA1_aligned.fasta"
    metadata_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_ha1_alignment_metadata.json"

    df = pd.read_csv(titers_path, sep="\t", low_memory=False)
    seq_map = read_fasta(str(aligned_path))
    with open(metadata_path, "r", encoding="utf-8") as f:
        alignment_meta = json.load(f)

    ref_name = str(alignment_meta["reference_sequence_id"])
    if ref_name not in seq_map:
        raise ValueError(f"Reference sequence id not found in aligned WIC HA1 FASTA: {ref_name}")

    ref_seq = seq_map[ref_name]
    ref_cols = [i for i, aa in enumerate(ref_seq) if aa != "-"]
    ha1_len = int(cfg.get("ha1_length", 328))
    if len(ref_cols) < ha1_len:
        raise ValueError(
            f"Reference HA1 has {len(ref_cols)} non-gap residues after alignment; expected >= {ha1_len}."
        )
    pos_cols = ref_cols[:ha1_len]

    strains = sorted(seq_map.keys())
    strain_to_idx = {s: i for i, s in enumerate(strains)}

    has_virus = df["virusSequenceId"].astype(str).isin(strains)
    has_serum = df["serumSequenceId"].astype(str).isin(strains)
    dropped_rows = int((~(has_virus & has_serum)).sum())
    df = df[has_virus & has_serum].copy()

    seq_array = np.array([list(seq_map[s]) for s in strains], dtype="U1")
    seq_pos = seq_array[:, pos_cols]

    # Exact aligned mature HA1 1-328 strings (preserving unresolved-state pattern, Item 12)
    id_to_ha1 = {s: "".join(seq_pos[strain_to_idx[s]]) for s in strains}
    df["virus_ha1_sequence"] = df["virusSequenceId"].astype(str).map(id_to_ha1)
    df["serum_ha1_sequence"] = df["serumSequenceId"].astype(str).map(id_to_ha1)

    virus_idx = df["virusSequenceId"].astype(str).map(strain_to_idx).to_numpy(dtype=int)
    serum_idx = df["serumSequenceId"].astype(str).map(strain_to_idx).to_numpy(dtype=int)
    virus_chars = seq_pos[virus_idx]
    serum_chars = seq_pos[serum_idx]

    change_df, virus_aa_df, serum_aa_df, substitution_df, diag = encode_sequence_features(
        virus_chars=virus_chars,
        serum_chars=serum_chars,
    )
    changes = diag["changes"]
    pair_unresolved = diag["pair_unresolved"]
    virus_unresolved = diag["virus_unresolved"]
    serum_unresolved = diag["serum_unresolved"]
    change_cols = list(change_df.columns)
    virus_covariate_names = list(virus_aa_df.columns)
    serum_covariate_names = list(serum_aa_df.columns)
    unique_substitutions = list(substitution_df.columns)

    df["ha1_mismatch_count"] = diag["mismatch_counts"]
    df["ha1_mismatch_rate"] = diag["mismatch_rates"]

    meta_cols = [
        "virusIsolate",
        "virusStrain",
        "virusSequenceId",
        "virus_ha1_sequence",
        "virusYear",
        "serumIsolate",
        "serumStrain",
        "serumSequenceId",
        "serum_ha1_sequence",
        "serumYear",
        "source",
        "titer_raw",
        "titer_censor_class",
        "titer_numeric",
        "titer_numeric_half_step",
        "log2_titer",
        "log2_titer_half_step",
        "homologous_log2_titer",
        "homologous_titer_source",
        "standardized_titer",
        "context_additive_intercept",
        "context_additive_fitted",
        "context_corrected_titer",
        "virus_passage_class",
        "reference_passage_class",
        "virus_passage_known",
        "reference_passage_known",
        "virusSourcePassageClass",
        "serumSourcePassageClass",
        "virusIsDecorated",
        "serumIsDecorated",
        "antiserum_class",
        "rbc_type",
        "rbc_species",
        "assay_date_label",
        "assay_year",
        "oseltamivir_present",
        "oseltamivir_nm",
        "ha1_mismatch_count",
        "ha1_mismatch_rate",
        "temporal_distance",
    ]
    meta_cols = [c for c in meta_cols if c in df.columns]
    distance_cols = get_distance_feature_cols(cfg)
    if "patristic_distance" in distance_cols:
        tree_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_patristic_tree.nwk"
        if not tree_path.exists():
            raise FileNotFoundError(f"Patristic tree not found for configured distance feature: {tree_path}")
        df["patristic_distance"] = compute_patristic_distances(
            tree_path=str(tree_path),
            left_ids=df["virusSequenceId"],
            right_ids=df["serumSequenceId"],
        ).to_numpy(dtype=float)
        meta_cols.append("patristic_distance")

    feature_matrix = pd.concat(
        [df[meta_cols].reset_index(drop=True), change_df, virus_aa_df, serum_aa_df],
        axis=1,
    )
    feature_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_feature_matrix.tsv"
    feature_matrix.to_csv(feature_out, sep="\t", index=False)

    substitution_feature_matrix = pd.concat(
        [df[meta_cols].reset_index(drop=True), substitution_df.reset_index(drop=True)],
        axis=1,
    )
    substitution_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_substitution_feature_matrix.tsv"
    substitution_feature_matrix.to_csv(substitution_out, sep="\t", index=False)

    observed_sites = pd.DataFrame(
        {
            "ha1_position": np.arange(1, ha1_len + 1, dtype=int),
            "n_changed_measurements": np.nansum(changes == 1.0, axis=0).astype(int),
            "n_missing_measurements": np.isnan(changes).sum(axis=0).astype(int),
            "n_virus_unresolved": virus_unresolved.sum(axis=0).astype(int),
            "n_serum_unresolved": serum_unresolved.sum(axis=0).astype(int),
        }
    )
    observed_sites_out = Path(cfg["output_dir"]) / f"{cfg['subtype']}_observed_site_changes.tsv"
    observed_sites.to_csv(observed_sites_out, sep="\t", index=False)

    missing_ratio = float(np.isnan(changes).sum() / changes.size)
    rows_with_any_unres = int(pair_unresolved.any(axis=1).sum())

    # Update cohort flow JSON with distinct HA1, sequence-ID, and repeated-pair counts (Item 09)
    flow_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_cohort_flow.json"
    flow_data = json.loads(flow_path.read_text(encoding="utf-8")) if flow_path.exists() else {}
    pair_id_counts = df.groupby(["virusSequenceId", "serumSequenceId"]).size()
    pair_ha1_counts = df.groupby(["virus_ha1_sequence", "serum_ha1_sequence"]).size()
    flow_data.update(
        {
            "modeled_rows": int(len(df)),
            "distinct_test_virus_names": int(df["virusStrain"].nunique()),
            "distinct_ref_virus_names": int(df["serumStrain"].nunique()),
            "distinct_test_sequence_ids": int(df["virusSequenceId"].nunique()),
            "distinct_ref_sequence_ids": int(df["serumSequenceId"].nunique()),
            "distinct_test_ha1_sequences": int(df["virus_ha1_sequence"].nunique()),
            "distinct_ref_ha1_sequences": int(df["serum_ha1_sequence"].nunique()),
            "distinct_ordered_pairs_by_id": int(len(pair_id_counts)),
            "repeated_ordered_pairs_by_id": int((pair_id_counts > 1).sum()),
            "distinct_ordered_pairs_by_ha1": int(len(pair_ha1_counts)),
            "repeated_ordered_pairs_by_ha1": int((pair_ha1_counts > 1).sum()),
            "unresolved_cell_fraction": missing_ratio,
            "rows_with_any_unresolved_position": rows_with_any_unres,
        }
    )
    flow_path.write_text(json.dumps(flow_data, indent=2), encoding="utf-8")

    lines = [
        f"Input processed WIC rows retained for HA1 modeling: {len(df)}",
        f"Rows dropped for missing HA1-aligned virus or serum sequence: {dropped_rows}",
        f"Aligned HA1 sequences available: {len(strains)}",
        f"Aligned HA1 reference sequence id: {ref_name}",
        f"Distinct test HA1: {df['virus_ha1_sequence'].nunique()}; distinct ref HA1: {df['serum_ha1_sequence'].nunique()}",
        f"HA1 positions used: 1-{ha1_len}",
        f"Feature matrix shape: {feature_matrix.shape}",
        f"Distance feature columns: {distance_cols}",
        f"Primary site-state covariates: {len(change_cols) + len(virus_covariate_names) + len(serum_covariate_names)}",
        f"Observed substitution features: {len(unique_substitutions)}",
        f"Pairwise missing fraction (gaps/ambiguous -> NaN): {missing_ratio:.6f} ({rows_with_any_unres} rows with >=1 unresolved site)",
        f"Feature matrix output: {feature_out}",
        f"Substitution matrix output: {substitution_out}",
        f"Observed-site summary: {observed_sites_out}",
    ]
    append_qc_log(cfg, "26_build_wic_model_features", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
