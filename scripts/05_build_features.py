#!/usr/bin/env python3
"""Build modeling feature matrix from matched titers and aligned HA sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from common import (
    AMBIGUOUS_AA,
    STANDARD_AA,
    append_qc_log,
    compute_patristic_distances,
    get_distance_feature_cols,
    load_config,
    read_fasta,
)


def encode_sequence_features(
    virus_chars: np.ndarray,
    serum_chars: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build site-state and substitution matrices with side-aware NaN missingness (Item 07).

    - Resolved residues are preserved on their own side even when the opposite side is unresolved.
    - Unresolved residues ('-', X/B/Z/J, or non-standard AA) yield NaN on that side's residue indicators.
    - Pairwise `change_{site}` and `sub_{site}_{ref}_{test}` yield NaN whenever either side is unresolved;
      zero is reserved strictly for observed matches or observed pairs without that substitution.
    """
    n_rows, n_sites = virus_chars.shape
    canonical_aa = sorted(STANDARD_AA)
    std_arr = np.array(canonical_aa, dtype="U1")

    virus_unresolved = ~np.isin(virus_chars, std_arr)
    serum_unresolved = ~np.isin(serum_chars, std_arr)
    pair_unresolved = virus_unresolved | serum_unresolved

    changes = (virus_chars != serum_chars).astype(float)
    changes[pair_unresolved] = np.nan

    change_cols = [f"change_{i}" for i in range(1, n_sites + 1)]
    change_df = pd.DataFrame(changes, columns=change_cols)

    virus_aa_parts = []
    virus_covariate_names = []
    serum_aa_parts = []
    serum_covariate_names = []
    for site_idx in range(n_sites):
        site = site_idx + 1
        virus_site = virus_chars[:, site_idx]
        serum_site = serum_chars[:, site_idx]
        v_unres = virus_unresolved[:, site_idx]
        s_unres = serum_unresolved[:, site_idx]

        observed_virus = sorted(set(virus_site) & STANDARD_AA)
        for aa in observed_virus:
            col = f"{aa}{site}"
            virus_covariate_names.append(col)
            arr = (virus_site == aa).astype(float)
            if v_unres.any():
                arr[v_unres] = np.nan
            virus_aa_parts.append(arr)

        observed_serum = sorted(set(serum_site) & STANDARD_AA)
        for aa in observed_serum:
            col = f"{site}{aa}"
            serum_covariate_names.append(col)
            arr = (serum_site == aa).astype(float)
            if s_unres.any():
                arr[s_unres] = np.nan
            serum_aa_parts.append(arr)

    virus_aa_df = pd.DataFrame(
        np.column_stack(virus_aa_parts) if virus_aa_parts else np.empty((n_rows, 0), dtype=float),
        columns=virus_covariate_names,
    )
    serum_aa_df = pd.DataFrame(
        np.column_stack(serum_aa_parts) if serum_aa_parts else np.empty((n_rows, 0), dtype=float),
        columns=serum_covariate_names,
    )

    substitution_coords = np.where((changes == 1.0) & ~pair_unresolved)
    substitution_labels = [
        f"sub_{pos + 1}_{serum_chars[row, pos]}_{virus_chars[row, pos]}"
        for row, pos in zip(*substitution_coords)
    ]
    unique_substitutions = sorted(set(substitution_labels))
    substitution_df = pd.DataFrame(index=np.arange(n_rows))
    if unique_substitutions:
        sub_index = {label: idx for idx, label in enumerate(unique_substitutions)}
        sub_matrix = np.zeros((n_rows, len(unique_substitutions)), dtype=float)
        # Mark unresolved pairs at each substitution's site as NaN (Item 07).
        for label, col_idx in sub_index.items():
            site_idx = int(label.split("_")[1]) - 1
            unres_rows = pair_unresolved[:, site_idx]
            if unres_rows.any():
                sub_matrix[unres_rows, col_idx] = np.nan
        for row, label in zip(substitution_coords[0], substitution_labels):
            sub_matrix[row, sub_index[label]] = 1.0
        substitution_df = pd.DataFrame(sub_matrix, columns=unique_substitutions)

    resolved_counts = np.sum(~pair_unresolved, axis=1)
    mismatch_counts = np.nansum(changes == 1.0, axis=1).astype(float)
    mismatch_rates = np.where(resolved_counts > 0, mismatch_counts / resolved_counts, np.nan)

    diagnostics = {
        "virus_unresolved": virus_unresolved,
        "serum_unresolved": serum_unresolved,
        "pair_unresolved": pair_unresolved,
        "changes": changes,
        "mismatch_counts": mismatch_counts,
        "mismatch_rates": mismatch_rates,
    }
    return change_df, virus_aa_df, serum_aa_df, substitution_df, diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h3n2.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    ha1_aligned_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA1_aligned.fasta"
    full_aligned_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_HA_aligned.fasta"
    model_region_len = int(cfg.get("model_region_length", cfg.get("ha1_length", 328)))
    if model_region_len == int(cfg.get("ha1_length", 328)) and ha1_aligned_path.exists():
        aligned_path = str(ha1_aligned_path)
        position_map_path = f"{cfg['output_dir']}/{cfg['subtype']}_ha1_position_map.csv"
    else:
        aligned_path = str(full_aligned_path)
        position_map_path = f"{cfg['output_dir']}/{cfg['subtype']}_mature_position_map.csv"

    titers_path = f"{cfg['output_dir']}/{cfg['subtype']}_matched_titers.csv"

    seq_map = read_fasta(aligned_path)
    df = pd.read_csv(titers_path)
    position_map = pd.read_csv(position_map_path)

    ref_name = cfg["reference_strain"]
    if ref_name not in seq_map:
        raise ValueError(f"Reference strain not found in aligned FASTA: {ref_name}")

    ref_seq = seq_map[ref_name]
    ref_cols = [i for i, aa in enumerate(ref_seq) if aa != "-"]
    if len(ref_cols) < model_region_len:
        raise ValueError(
            f"Reference has {len(ref_cols)} non-gap residues after trimming; expected >= {model_region_len}."
        )
    pos_cols = ref_cols[:model_region_len]

    strains = sorted(seq_map.keys())
    strain_to_idx = {s: i for i, s in enumerate(strains)}

    missing_virus = df[~df["virus_strain_matched"].isin(strains)]
    missing_serum = df[~df["serum_strain_matched"].isin(strains)]
    if len(missing_virus) or len(missing_serum):
        raise ValueError(
            "Matched titers contain strain IDs absent from alignment. "
            f"Missing virus rows={len(missing_virus)}, missing serum rows={len(missing_serum)}"
        )

    seq_array = np.array([list(seq_map[s]) for s in strains], dtype="U1")
    seq_pos = seq_array[:, pos_cols]

    # Exact aligned HA1 1-328 string per strain (preserving unresolved-state pattern, Item 12)
    ha1_len = int(cfg.get("ha1_length", 328))
    ha1_pos_cols = ref_cols[:ha1_len]
    strain_to_ha1 = {s: "".join(seq_array[strain_to_idx[s], ha1_pos_cols]) for s in strains}
    df["virus_ha1_sequence"] = df["virus_strain_matched"].map(strain_to_ha1)
    df["serum_ha1_sequence"] = df["serum_strain_matched"].map(strain_to_ha1)

    virus_idx = df["virus_strain_matched"].map(strain_to_idx).to_numpy(dtype=int)
    serum_idx = df["serum_strain_matched"].map(strain_to_idx).to_numpy(dtype=int)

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

    df["virusYear"] = pd.to_numeric(df["virusYear"], errors="coerce")
    df["serumYear"] = pd.to_numeric(df["serumYear"], errors="coerce")
    df["temporal_distance"] = (df["virusYear"] - df["serumYear"]).abs()
    distance_cols = get_distance_feature_cols(cfg)
    if "patristic_distance" in distance_cols:
        tree_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_patristic_tree.nwk"
        if not tree_path.exists():
            raise FileNotFoundError(f"Patristic tree not found for configured distance feature: {tree_path}")
        df["patristic_distance"] = compute_patristic_distances(
            tree_path=str(tree_path),
            left_ids=df["virus_strain_matched"],
            right_ids=df["serum_strain_matched"],
        ).to_numpy(dtype=float)

    meta_cols = [
        "virusIsolate",
        "virusStrain",
        "virus_strain_matched",
        "virus_ha1_sequence",
        "virusYear",
        "serumIsolate",
        "serumStrain",
        "serum_strain_matched",
        "serum_ha1_sequence",
        "serumYear",
        "source",
        "lab",
        "titer_raw",
        "titer_censor_class",
        "titer_numeric",
        "titer_numeric_half_step",
        "log2_titer",
        "log2_titer_half_step",
        "homologous_log2_titer",
        "homologous_titer_source",
        "standardized_titer",
        "serum_potency",
        "virus_avidity",
        "additive_intercept",
        "additive_fitted",
        "corrected_titer",
        "ha1_mismatch_count",
        "ha1_mismatch_rate",
        "temporal_distance",
    ]
    meta_cols = [c for c in meta_cols if c in df.columns]
    if "patristic_distance" in df.columns and "patristic_distance" not in meta_cols:
        meta_cols.append("patristic_distance")

    feature_matrix = pd.concat(
        [df[meta_cols].reset_index(drop=True), change_df, virus_aa_df, serum_aa_df],
        axis=1,
    )

    out_path = f"{cfg['output_dir']}/{cfg['subtype']}_feature_matrix.csv"
    feature_matrix.to_csv(out_path, index=False)

    substitution_feature_matrix = pd.concat(
        [df[meta_cols].reset_index(drop=True), substitution_df.reset_index(drop=True)],
        axis=1,
    )
    substitution_out_path = f"{cfg['output_dir']}/{cfg['subtype']}_substitution_feature_matrix.csv"
    substitution_feature_matrix.to_csv(substitution_out_path, index=False)

    observed_sites = (
        pd.DataFrame(
            {
                "mature_position": np.arange(1, model_region_len + 1, dtype=int),
                "n_changed_measurements": np.nansum(changes == 1.0, axis=0).astype(int),
                "n_missing_measurements": np.isnan(changes).sum(axis=0).astype(int),
                "n_virus_unresolved": virus_unresolved.sum(axis=0).astype(int),
                "n_serum_unresolved": serum_unresolved.sum(axis=0).astype(int),
            }
        )
        .merge(position_map, on="mature_position", how="left")
    )
    observed_sites_path = f"{cfg['output_dir']}/{cfg['subtype']}_observed_site_changes.csv"
    observed_sites.to_csv(observed_sites_path, index=False)

    missing_ratio = float(np.isnan(changes).sum() / changes.size)
    rows_with_any_unres = int(pair_unresolved.any(axis=1).sum())

    # Update cohort flow JSON with distinct HA1 and pair counts (Item 09)
    flow_path = Path(cfg["output_dir"]) / f"{cfg['subtype']}_cohort_flow.json"
    flow_data = json.loads(flow_path.read_text(encoding="utf-8")) if flow_path.exists() else {}
    pair_id_counts = df.groupby(["virus_strain_matched", "serum_strain_matched"]).size()
    pair_ha1_counts = df.groupby(["virus_ha1_sequence", "serum_ha1_sequence"]).size()
    flow_data.update(
        {
            "model_region_length": model_region_len,
            "modeled_rows": int(len(df)),
            "distinct_test_virus_names": int(df["virus_strain_matched"].nunique()),
            "distinct_ref_virus_names": int(df["serum_strain_matched"].nunique()),
            "distinct_serum_isolates": int(df["serumIsolate"].nunique()),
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
        f"Input rows: {len(df)}",
        f"Aligned FASTA used: {aligned_path}",
        f"Aligned strains available: {len(strains)}",
        f"Reference strain: {ref_name}",
        f"Modeled mature positions: 1-{model_region_len}",
        f"Distinct test HA1 sequences: {df['virus_ha1_sequence'].nunique()}; distinct ref HA1: {df['serum_ha1_sequence'].nunique()}",
        f"Feature matrix shape: {feature_matrix.shape}",
        f"Primary site-state covariates: {len(change_cols) + len(virus_covariate_names) + len(serum_covariate_names)}",
        f"Distance feature columns: {distance_cols}",
        f"Substitution feature matrix shape: {substitution_feature_matrix.shape}",
        f"Observed substitution features: {len(unique_substitutions)}",
        f"Pairwise missing fraction (gaps/ambiguous -> NaN across all pair features): {missing_ratio:.6f} ({rows_with_any_unres} rows with >=1 unresolved site)",
        f"Output: {out_path}",
        f"Substitution-feature output: {substitution_out_path}",
        f"Observed-site summary: {observed_sites_path}",
    ]
    append_qc_log(cfg, "05_build_features", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
