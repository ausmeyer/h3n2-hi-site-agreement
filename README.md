# What does agreement on hemagglutinin positions tell us about influenza A(H3N2) antigenic evolution?

Reproducibility code, configuration files, and accession lists for Meyer & Santillana (2026). This repository contains **no GISAID sequences or metadata, no precomputed outputs, and no manuscript files**.

## 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate h3n2-hi-site-agreement
```

Reference versions: Python 3.11.13 (`lightgbm` 4.2.0, `shap` 0.44.0, `scikit-learn` 1.4.0, `pandas` 2.1.4, `numpy` 1.26.3, `scipy` 1.11.4, `biopython` 1.85), MAFFT v7.526, FastTree v2.1.11.

## 2. Fetch Public Data (Non-GISAID)

Run one command to download and SHA-256-verify the public HI datasets (Bedford et al. 2014 via pinned `trvrb/flux` commit `39e14083dd2c`; Gregory et al. 2023 WIC CSV via University of Glasgow DOI `10.5525/gla.researchdata.1405`, CC BY 4.0; Harvey et al. 2023 HA1 alignment via `will-harvey/Flu_g2p_mapping`) and fetch the 65 public GenBank/IRD HA protein sequences listed in `data/accessions/genbank_accessions_neher_bedford.tsv`:

```bash
python3 scripts/fetch_public_inputs.py --email you@example.org
```

*(Optional: pass `--api-key <NCBI_KEY>` for faster NCBI Entrez downloads.)*

## 3. Download GISAID Sequences and Metadata

GISAID sequences and metadata cannot be redistributed. Registered [GISAID](https://gisaid.org/) users can retrieve all **4,128** isolates via **`EPI_SET_261214sh`** ([https://doi.org/10.55876/gis8.261214sh](https://doi.org/10.55876/gis8.261214sh)) or by pasting the bare `EPI_ISL_` accession IDs from `data/accessions/gisaid_accessions_all.tsv` (or `gisaid_accessions_primary.tsv` for the 3,678 primary-cohort isolates only) into GISAID EpiFlu **Search → Isolate ID**:

1. **HA Protein FASTA:** Select all matched isolates → **Download → Sequences (Protein FASTA)** → Segment: **HA**, FASTA header fields (pipe-delimited `|`): `Isolate ID | Isolate name | Collection date | Passage details/history | Submission date | Submitting lab`.
   - Save a copy at `H3N2-WIC/data/raw/gisaid/gisaid_epiflu_sequence.fasta`.
   - Save (or symlink) the same FASTA (or a download of the 336 IDs in `data/accessions/gisaid_accessions_neher_bedford.tsv`) at `H3N2/gisaid_sequences.fasta`.
2. **Isolate Metadata (`.xls`):** From the same selection → **Download → Isolates as XLS** (splitting into batches if needed to stay under GISAID's per-download limit) and save as `H3N2-WIC/data/raw/gisaid/gisaid_meta_*.xls`.

Accession lists provided under `data/accessions/`:

| File | Count | Scope |
|---|---:|---|
| `gisaid_accessions_all.tsv` | 4,128 | All GISAID isolates (primary + unfiltered WIC; matches `EPI_SET_261214sh`) |
| `gisaid_accessions_primary.tsv` | 3,678 | Primary cohorts only (Neher/Bedford + filtered WIC) |
| `gisaid_accessions_neher_bedford.tsv` | 336 | Post-QC Neher/Bedford GISAID isolates |
| `gisaid_accessions_wic_primary.tsv` | 3,395 | Filtered WIC (`CELL`/`CELL` + cell/original sequence) GISAID isolates |
| `gisaid_accessions_wic_all.tsv` | 3,953 | All matched WIC GISAID isolates (incl. unfiltered sensitivity) |
| `genbank_accessions_neher_bedford.tsv` | 65 | Public GenBank/IRD HA accessions for Neher/Bedford |

Open-access (CC BY 4.0) per-site benchmark tables used for Fig. S3B are included in `data/published_site_tables/`.

## 4. Run the Full Pipeline

```bash
python3 scripts/run_full_reproduction.py
```

This runs all 10 stages sequentially (Neher/Bedford primary & patristic models, WIC sequence adjudication, unfiltered & filtered WIC primary & patristic models, all sensitivity analyses, SHAP attributions, control rankings, 1998–2011 amino acid comparisons, and all figures/tables) and writes outputs to `results/`.

## 5. Output Map

| Manuscript / Supplement Display | Generated File |
|---|---|
| Table 1 & Table S2 (model & sensitivity RMSE / Spearman $\rho$) | `results/tables/performance.tsv`, `results/tables/paired_differences.tsv`, `results/tables/table_s1_model_performance.tsv` |
| Figure 1 (shared positions & 1998–2011 amino acid comparisons) | `results/figures/fig1_comparisons.pdf` |
| Table S1 (assay selection & reference-titer flow) | `results/tables/table_s3_cohort_flow.tsv` |
| Table S3 (amino acid differences across sampling periods) | `results/tables/comparison_counts.tsv`, `results/tables/denominators.tsv`, `results/tables/years.tsv` |
| Table S4 (control rankings & published HI overlap) | `results/tables/rank_overlap.tsv`, `results/tables/table_s2_reference_overlap.tsv` |
| Figures S1 & S2 (top-30 SHAP rankings, Neher/Bedford & WIC) | `results/figures/figS1_neher_bedford_top30.pdf`, `results/figures/figS2_wic_filtered_top30.pdf` |
| Figure S3 (concordance with HI & sequence-based studies) | `results/figures/figS3_cross_study_concordance.pdf` |
| Feature-level SHAP tables (supplementary data) | `results/tables/table_s4_neher_bedford_shap_values.tsv`, `results/tables/table_s5_wic_filtered_shap_values.tsv` |

## Acknowledgments & License

We gratefully acknowledge all data contributors—Originating and Submitting laboratories—who shared sequences and metadata via [GISAID](https://gisaid.org/) (`EPI_SET_261214sh`, DOI [`10.55876/gis8.261214sh`](https://doi.org/10.55876/gis8.261214sh)), as well as the WHO Collaborating Centre for Reference and Research on Influenza (Francis Crick Institute, London) and the authors of Bedford et al. (2014), Gregory et al. (2023), and Harvey et al. (2023).

Code is released under the [MIT License](LICENSE). Source data retain their original terms.
