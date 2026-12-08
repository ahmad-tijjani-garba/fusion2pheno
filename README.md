# Fusion2Pheno

Code and data products for the study *Beyond benchmark accuracy: auditing protein language models for gene fusion pathogenicity prediction and paediatric cancer driver prioritisation*.

The study asks whether fusion-pathogenicity predictors built on protein language models (pLMs) learn about the fused protein, or whether they recognise gene identity and data provenance. It audits and controls each shortcut in turn and compares pLM-based models with baselines that see only that shortcut:

1. **Public-code reconstruction.** Reconstruct the FusionPath dataset from its public code (commit `6f0733d`) and characterise its labels.
2. **Leakage-controlled splits.** Random rows, then random sequences, then fusion pairs held out, then whole genes held out.
3. **Gene-role-free labels.** Cancer-evidence fusions vs normal-tissue chimeras, with both classes drawn from one source, plus a provenance- and layout-matched set.
4. **Paediatric evaluation.** A known-driver challenge panel of 54 driver fusions (47 with protein sequences) with tumour passengers as negatives, and a retrospective triage of fusion calls from 91 paediatric tumours, scored under both label sets.

The analyses follow a shortcut-aware auditing framework (Section 3.1 of the paper): a stated target, unit and estimand (the gain from adding embeddings to baseline evidence), generalisation levels C1-C4, label-circularity, overlap and provenance checks, dependence-aware intervals and tests of clinical applicability.

All confidence intervals resample genes (Equation 3 of the paper); a two-level bootstrap that also resamples gene assignments, Nadeau-Bengio corrected resampled t intervals and a coverage simulation with retrained models are included.

## Layout

```
src/       analysis code (Python and shell); every script starts with a docstring describing its inputs and outputs
jobs/      Slurm job scripts used on the clusters (partitions and resources must be adapted)
figures/   make_figures.py: draws Figures 2-6, renders Figure 1 and writes the plotted values
           tikz/Figure1.tex: Figure 1 (study design) in TikZ, with its compiled Figure1.pdf
```

All paths are resolved in `src/f2p_root.py` from environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `F2P_ROOT` | project root holding `data/`, `derived/`, `models/` and `results/` | this repository |
| `F2P_CACHE` | large caches (Pfam files, per-residue embeddings) | `$F2P_ROOT/cache` |
| `MMSEQS` | MMseqs2 binary | `mmseqs` on `PATH` |
| `F2P_VENV` | Python virtual environment (job scripts) | `$F2P_ROOT/.venv` |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export F2P_ROOT=$PWD
bash src/fetch_annotation.sh   # GENCODE v50, HGNC
bash src/fetch_labels.sh       # label sources for the gene-role-free labels
bash src/fetch_models.sh       # ProtT5-XL, ProtBERT, ESM-2 3B, MMseqs2
```

ESM-2 650M and FusOn-pLM are downloaded from Hugging Face on first use. FusOn-pLM is released under CC BY-NC-ND 4.0, so its embeddings are not redistributed here; regenerate them with the embedding scripts.

## Pipeline

| Stage | Paper section | Scripts |
|---|---|---|
| Reconstruct FusionPath's dataset; label the paediatric panel with its rules | 3.2, 4.1 | `setup_rebuild.sh`, `jobs/rebuild_fusionpath.sbatch`, `summarise_rebuild.py`, `label_panel_fusionpath_rules.py` |
| FusionPath-style splits and leakage | 3.3, 4.2 | `make_splits.py`, `train_baselines.py`, `fp_benchmark_rev.py` |
| Gene-role-free labels and translated sequences | 3.4, 3.5 | `build_labels.py`, `build_labels_v2.py`, `translate_breakpoints.py` |
| Embeddings and pooling (mean, partner-aware, junction) | 3.6 | `embed_sequences.py`, `embed_any.py`, `embed_pooled.py`, `junction_coverage_uniprot.py` |
| Sequence models on FusionPath-style labels | 3.7, 4.3 | `train_seq_models.py`, `fp_benchmark_rev.py`, `eval_pooling.py`, `pooling_repeats.py`, `compare_junction_sources.py` |
| FusionPath-inspired reimplementation and domain-retention baseline | 3.9, 4.3 | `pfam_scan.py`, `export_domain_features.py`, `fpr_train.py`, `reanalysis_gaps.py` |
| Gene-role-free benchmark: pooled, single-source, family split, domains | 3.7, 4.4 | `train_v2.py`, `train_v2_checks.py`, `train_v2_matched.py`, `train_v2_domains.py` |
| Attention-pooling and LoRA probes | 3.8, 4.4 | `probes_v2.py`, `reanalysis_probes.py` |
| Review analyses: stricter labels, missing-partner flags, paralogues, data-source split, reduced and stacked embeddings, probes of what embeddings encode, matched set, AUPRC, two-level bootstrap | 3.7, 3.11, 4.3, 4.4 | `round2_extra.py`, `source_split.py`, `round3_embed.py`, `round3b.py`, `matched_vs_source.py`, `matched_details.py` |
| Further review analyses: primary comparisons with Holm correction and a permutation test of the both-genes-unseen subset (saved predictions); FusionPath-style labels under the published OR reading; data-source, formatting, wild-type-only and length baselines; panel baselines; matched-set redraws | 3.11, 4.2–4.5 | `round4_local.py`, `round4_cluster.py` |
| Figure 2 data: real fusion protein architectures and the embedding map | 3.1 | `fig2_architectures.py`, `fig2_embedding_map.py` |
| Equal-budget hyperparameter search for the primary comparisons; FusionPath-style labels under the OR reading with every record embedded (missing sequences embedded with `embed_any.py`) | 3.7, 4.3, 4.4 | `round4_tune.py`, `round4_orfull.py` |
| Second review round: OR reading with normal-tissue records kept benign; paired permutation test of the both-genes-unseen subset | 4.3, 4.4 | `round5_orfix.py`, `round5_paired_perm.py` |
| Second review round: translation attrition and transcript choice; Mitelman reference-size cut-off at 50, 100 and 500 cases; coverage of pair- and gene-resampled intervals in simulated data | 3.4, 3.5, 3.12, 4.4 | `round5_extra.py`, `round5_coverage.py` |
| Retrospective triage test on OpenPBTA tumour fusion calls (Arriba, release v23): candidate selection, GENCODE v50 re-translation, classifiers trained without the driver pairs or genes, per-tumour ranking | 3.11, 4.6 | `triage_build.py`, `triage_translate.py`, `triage_score.py` |
| Second triage cohort (CICERO calls of 80 paediatric tumours, hg19 lifted to GRCh38) and the paediatric panel at curated junctions (CIViC, CICERO-validated, OpenPBTA, most-reported) | 3.10, 3.11, 4.5, 4.6 | `liftover_chain.py`, `triage_ext.py`, `panel_junction.py` |
| Third review round: triage reanalysis (same-gene calls removed, ties shared, per-driver weighting, two-stage bootstrap, Holm family) and the read-through cut-off at 100 and 500 kb | 3.11, 3.12, 4.4, 4.6 | `triage_metrics.py`, `round5_extra.py` |
| Round-7 review: generalisation scenarios C1-C4 under both label sets; physicochemical and disorder baseline; primary family with Nadeau-Bengio intervals; provenance-adjusted matched set; concordant translations and attrition verification; FusOn-pLM pretraining exposure | 3.3-3.5, 4.2-4.4 | `round7_bench.py`, `physchem.py`, `round7_nb.py` |
| Round-7 review: junction perturbations (alternative breakpoints, masked or shuffled junction, fragments) and Pfam domains of perturbed products and triage candidates | 3.4, 4.3 | `round7_seq.py`, `round7_pert.py` |
| Round-7 review: panel with tumour passengers as negatives; same-cohort driver-versus-passenger benchmark, evidence tiers, patient-level results and the combined clinical-evidence model | 3.5, 4.5, 4.6 | `panel_junction.py`, `round7_tiers.py`, `round7_local.py` |
| Round-7 review: retrained-model coverage simulation, equivalence-margin sensitivity, calibration | 3.6, 4.7 | `round7_coverage.py`, `round7_local.py`, `round7_calibration.py` |
| Release data products (labels, split manifests, predictions, model snapshots, checksums) | — | `round7_release.py` |
| Paediatric known-driver challenge panel | 3.10, 4.5 | `make_rev_inputs.py`, `score_panel.py`, `score_panel_v2.py`, `fp_panel_rev.py`, `panel_pretrain_overlap.py`, `panel_partners.py`, `fusondb_paediatric_coverage.py` |
| Gene-resampled intervals, length bins, provenance of reported numbers | 3.11 | `reanalysis.py`, `bootstrap_cis.py`, `reanalysis_length.py`, `provenance.py` |
| Figures | — | `figures/make_figures.py`, `figures/tikz/Figure1.tex` |

Most scripts that train models were run as Slurm jobs; `jobs/rev_cpu.sbatch` and `jobs/rev_job.sbatch` run any command line, for example:

```bash
sbatch -J v2 jobs/rev_cpu.sbatch "python -u train_v2.py --seeds $(seq -s ' ' 1 50) --subsets AB_all AB_nonRT"
```

To rebuild Figure 1 after editing it, compile `figures/tikz/Figure1.tex` with any LaTeX engine (for example `tectonic Figure1.tex` or `pdflatex Figure1.tex`) and rerun `figures/make_figures.py`.

## Data

The input data come from their original providers and are subject to their terms: FusionPath code and inputs, FusionGDB2, ChimerDB 4.0, CIViC, the Network of Cancer Genes, ClinGen, the Mitelman database, the CTAT fusion library, Singh et al. (2020), FusOn-DB, OpenPBTA (release v23), the CICERO evaluation call sets of Tian et al. (2020), GENCODE v50, MANE, UniProtKB and HGNC. Files that may not be redistributed, such as the CTAT fusion library, are regenerated by the scripts from the original downloads.

The derived data products are attached to release [v1.0](../../releases/tag/v1.0) and listed with their SHA-256 checksums in `MANIFEST.csv` (also Supplementary Table S4b of the paper):

| File | Contents |
|---|---|
| `labels/fusionpath_style_labels.csv.gz` | reconstructed FusionPath-style records: raw and HGNC-normalised genes, partner roles and annotation flags, label, sequence SHA-1 |
| `labels/gene_role_free_pair_evidence.csv.gz` | gene-role-free label of every gene pair with each evidence column |
| `labels/gene_role_free_sequences.csv.gz` | breakpoints translated through one pipeline: coordinates, transcripts, frame and product |
| `splits/fusionpath_style_splits.csv.gz` | row-level train/validation/test membership for every FusionPath-style split |
| `splits/gene_role_free_splits.csv.gz` | pair-level membership for the 51 held-out-gene assignments |
| `predictions/*.csv.gz` | per-record and per-pair test scores of every model in the main, scenario, matched and concordant analyses |
| `models/model_snapshots.csv` | Hugging Face identifiers and snapshot hashes of ESM-2 650M, ESM-2 3B, ProtT5-XL, ProtBERT and FusOn-pLM |

## Regenerating results, figures and tables

1. Set up the environment and download the inputs (Setup above); `requirements-lock.txt` pins every package of the analysis environment.
2. Reconstruct the FusionPath dataset (`setup_rebuild.sh`, `jobs/rebuild_fusionpath.sbatch`) and build the gene-role-free labels and sequences (`build_labels_v2.py`, `translate_breakpoints.py`); the released labels and split manifests can be used to check the reconstruction (compare the SHA-1 columns).
3. Embed the sequences (`embed_any.py`, `jobs/embed_rev.sbatch`) and run the analyses in the order of the Pipeline table; each script writes its results under `results/`.
4. Recompute every interval from the saved predictions with `reanalysis.py` and `bootstrap_cis.py`; the released predictions can be used directly, without retraining.
5. Draw the figures with `python figures/make_figures.py <results_dir> <figures_dir> <figure_data_dir>`; Figure 1 is compiled from `figures/tikz/Figure1.tex`. The paper's tables are assembled from the CSV files under `results/` named in each table's caption and in the Supplementary Tables workbook.

## Software

Python 3.12, PyTorch 2.15, Transformers 5.23, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5, SciPy 1.18, PyHMMER 0.12 and MMseqs2. Direct dependencies are pinned in `requirements.txt` and the full analysis environment in `requirements-lock.txt`.

## Licence

The code is released under the MIT licence (`LICENSE`). Derived data products are released for research use under CC BY 4.0, subject to the terms of the original data providers listed above; FusOn-pLM (CC BY-NC-ND 4.0) embeddings are not redistributed.

## Citation

Citation details will be added on publication.
