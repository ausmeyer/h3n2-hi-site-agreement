#!/usr/bin/env python3
"""Run the full H3N2 HI reproduction pipeline from prepared public + GISAID inputs."""

from __future__ import annotations

import glob
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

REQUIRED_FILES = [
    ("H3N2/H3N2_HI_data.tsv", "Run scripts/fetch_public_inputs.py"),
    ("H3N2/H3N2_seq_data.tsv", "Run scripts/fetch_public_inputs.py"),
    ("H3N2/genbank_sequences.fasta", "Run scripts/fetch_public_inputs.py --email <EMAIL>"),
    ("H3N2/gisaid_sequences.fasta", "Download GISAID HA protein FASTA (README Step 2)"),
    ("H3N2-WIC/data/raw/WIC-HI-H3N2.csv", "Run scripts/fetch_public_inputs.py"),
    ("H3N2-WIC/data/raw/repo/h3n2_ha1_aa_repo.fasta", "Run scripts/fetch_public_inputs.py"),
    ("H3N2-WIC/data/raw/gisaid/gisaid_epiflu_sequence.fasta", "Download GISAID HA protein FASTA (README Step 2)"),
]


def check_inputs() -> None:
    missing = [(p, hint) for p, hint in REQUIRED_FILES if not (ROOT / p).is_file()]
    xls_files = glob.glob(str(ROOT / "H3N2-WIC/data/raw/gisaid/gisaid_meta_*.xls"))
    if not xls_files:
        missing.append(("H3N2-WIC/data/raw/gisaid/gisaid_meta_*.xls", "Download GISAID EpiFlu isolate metadata .xls (README Step 2)"))
    if missing:
        lines = ["Missing required input files before running pipeline:"]
        for path, hint in missing:
            lines.append(f"  - {path}  ({hint})")
        raise FileNotFoundError("\n".join(lines))


def run_step(label: str, cmd: list[str]) -> None:
    t0 = time.perf_counter()
    print(f"\n=== {label} ===", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"--- Done: {label} ({time.perf_counter() - t0:.1f}s) ---", flush=True)


def main() -> None:
    check_inputs()

    stages = [
        ("Stage 1: Neher/Bedford primary pipeline", [PY, "scripts/run_full_pipeline.py", "--config", "configs/h3n2.json", "--skip-fetch", "--keep-intermediates"]),
        ("Stage 2: Neher/Bedford + patristic tree sensitivity", [PY, "scripts/run_h3n2_patristic_pipeline.py", "--config", "configs/h3n2_patristic.json", "--skip-fetch", "--keep-intermediates"]),
        ("Stage 3a: WIC manifest template", [PY, "scripts/12_build_wic_manifest.py"]),
        ("Stage 3b: WIC autofill from Neher/Bedford index", [PY, "scripts/13_autofill_wic_manifest.py"]),
        ("Stage 3c: WIC match Harvey et al. HA1 alignment", [PY, "scripts/16_match_wic_repo_ha1.py"]),
        ("Stage 3d: WIC match local GISAID FASTA", [PY, "scripts/18_match_wic_local_gisaid_ha1.py"]),
        ("Stage 3e: WIC duplicate & passage resolution", [PY, "scripts/22_resolve_wic_duplicate_isolates.py"]),
        ("Stage 3f: WIC final modeling inputs", [PY, "scripts/23_build_wic_final_model_inputs.py"]),
        ("Stage 4: WIC unfiltered pipeline (also builds shared HA1 1-328 alignment)", [PY, "scripts/28_run_wic_ha1_model_pipeline.py", "--config", "H3N2-WIC/config/wic_ha1_model.json", "--keep-intermediates"]),
        ("Stage 5: WIC filtered (strict CELL) primary pipeline", [PY, "scripts/36_run_wic_ha1_filtered_pipeline.py", "--config", "H3N2-WIC/config/wic_ha1_no_egg_mixed_unknown.json", "--keep-intermediates"]),
        ("Stage 6: WIC unfiltered + patristic tree sensitivity", [PY, "scripts/35_run_wic_ha1_patristic_pipeline.py", "--config", "H3N2-WIC/config/wic_ha1_patristic_model.json", "--keep-intermediates"]),
        ("Stage 7: WIC filtered + patristic tree sensitivity", [PY, "scripts/37_run_wic_ha1_filtered_patristic_pipeline.py", "--config", "H3N2-WIC/config/wic_ha1_no_egg_mixed_unknown_patristic.json", "--keep-intermediates"]),
        ("Stage 8: Methodological sensitivities & diagnostics", [PY, "scripts/45_run_revision_sensitivities.py", "--out-dir", "results/tables", "--skip-accession-exports"]),
        ("Stage 9a: Master site and literature comparison", [PY, "scripts/38_build_master_site_model_comparison.py"]),
        ("Stage 9b: Cross-study concordance figure (Fig. S3)", [PY, "scripts/39_generate_cross_study_figure.py"]),
        ("Stage 9c: Summary tables (Tables 1 & S1-S4)", [PY, "scripts/41_generate_supplement_tables.py"]),
        ("Stage 10: 1998-2011 amino acid comparisons & Figure 1", [PY, "scripts/47_generate_overview_and_figure1.py"]),
    ]

    for label, cmd in stages:
        run_step(label, cmd)

    print("\nAll stages completed. Final outputs are in results/tables/ and results/figures/.", flush=True)


if __name__ == "__main__":
    main()
