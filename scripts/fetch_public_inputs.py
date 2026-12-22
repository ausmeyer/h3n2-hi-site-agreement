#!/usr/bin/env python3
"""Download and SHA-256-verify all public non-GISAID source files, then fetch GenBank HA sequences."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_FILES = [
    (
        "H3N2/H3N2_HI_data.tsv",
        "https://raw.githubusercontent.com/trvrb/flux/39e14083dd2ce119b81b0fd777551120ea6c8837/data/H3N2_HI_data.tsv",
        "0a1575e3b13691ea70c5bd9124084e856f40e4c95a873771fa5bde262906ec89",
    ),
    (
        "H3N2/H3N2_seq_data.tsv",
        "https://raw.githubusercontent.com/trvrb/flux/39e14083dd2ce119b81b0fd777551120ea6c8837/data/H3N2_seq_data.tsv",
        "f83c74cc3fe74c619dbd0b23c36663bdef6c27e8c9b86205b103bd4536450d88",
    ),
    (
        "H3N2-WIC/data/raw/WIC-HI-H3N2.csv",
        "https://researchdata.gla.ac.uk/1405/2/WIC-HI-H3N2.csv",
        "d19ccbc986a3e53d8d23927ef7e30cc4c2440fd0649581b14995ff5795044ff9",
    ),
    (
        "H3N2-WIC/data/raw/repo/h3n2_ha1_aa_repo.fasta",
        "https://raw.githubusercontent.com/will-harvey/Flu_g2p_mapping/main/dataset_h3n2/h3n2_ha1_aa.fasta",
        "7abdf81fd61edfe18dce20789052ce2270d989c9947c23d4c5fbe231eafd63f3",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, expected_sha256: str, force: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        digest = sha256_file(dst)
        if digest == expected_sha256:
            print(f"[OK] Already verified: {dst.relative_to(ROOT)}")
            return
        print(f"[WARN] Checksum mismatch on existing {dst.relative_to(ROOT)}; re-downloading...")
    print(f"[GET] {url} -> {dst.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "h3n2-hi-site-agreement/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    digest = sha256_file(dst)
    if digest != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {dst.relative_to(ROOT)}: got {digest}, expected {expected_sha256}"
        )
    print(f"[OK] Verified SHA-256: {dst.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--email", required=True, help="Email address for NCBI Entrez requests (65 GenBank/IRD HA sequences).")
    p.add_argument("--api-key", default=None, help="Optional NCBI Entrez API key.")
    p.add_argument("--force", action="store_true", help="Re-download existing files even if SHA-256 matches.")
    p.add_argument("--skip-genbank", action="store_true", help="Download archive files only; skip NCBI Entrez sequence fetch.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for rel, url, expected in PUBLIC_FILES:
        download(url, ROOT / rel, expected, force=args.force)

    if not args.skip_genbank:
        cmd = [sys.executable, "scripts/01_fetch_sequences.py", "--config", "configs/h3n2.json", "--email", args.email]
        if args.api_key:
            cmd.extend(["--api-key", args.api_key])
        print(f"[RUN] {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(ROOT), check=True)

    print("\nPublic inputs ready. Next: place GISAID downloads per README.md Step 2, then run scripts/run_full_reproduction.py.")


if __name__ == "__main__":
    main()
