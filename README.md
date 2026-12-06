# Exon-CNN-PSO: coding-exon window classification with a PSO-searched CNN

This repository contains the code, data and outputs behind the **revised** manuscript
"Exon-CNN-PSO" (Scientific Reports, major revision). Every number, table and figure
in the revised manuscript is produced by `bash run_all.sh` and stored in `results/`.

> **What changed since the original submission.** The original pipeline split
> overlapping windows at random and applied SMOTE before cross-validation, so
> near-identical and synthetic windows appeared on both sides of the split. Its
> outputs are kept unchanged in `archive/original_submission_output/` for
> traceability. The revised pipeline splits by gene, applies SMOTE only to training
> data, runs the PSO search on development genes only, and evaluates once on
> held-out test genes. See `REVISION_NOTES.md` for the full list of changes.

## Pipeline

1. **Data** – `data/genbank/`: the 293 GenBank records listed in `config.json`
   (2 are excluded: `M18006` is a bacterial 50-bp record, `Z46254` has no organism);
   291 human genes remain.
2. **Labels** – a nucleotide is *coding* if it lies in an annotated `CDS` segment.
   200-bp windows are taken every 50 bp; a window is positive if its centre
   nucleotide is coding (`data/extractor.py`).
3. **Encoding** – 4-channel one-hot (A, C, G, T); ambiguous bases are all-zero.
4. **Leakage-safe splitting** (`data/splits.py`) – genes are grouped by shared
   20-mers (no gene pair exceeded the similarity thresholds, so every gene is its
   own group). One stratified group fold (≈1/7 of genes, 39 genes) is held out as the
   test set; all remaining work uses only the 252 development genes.
5. **Imbalance** – SMOTE (k = 5) is applied to training windows only, after
   splitting; validation and test windows are never resampled.
6. **PSO search** (`model/optimizer.py`, `experiments/e2_architecture_search.py`) –
   8 particles × 8 iterations over layers, filters, kernels, pooling, dense units,
   dropout and learning rate; fitness = AUPRC on inner-validation development genes.
   A random search with the same budget is run as a control.
7. **Assessment** – gene-grouped 5-fold CV on development genes (train vs validation
   gap), then 5 final models (different seeds) trained on all development genes with
   early stopping on a gene-held-out eighth, evaluated **once** on the test genes.

## Reproduce

```bash
conda create -y -p .venv python=3.11
.venv/bin/python -m pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` takes 4–6 hours on a 10-core CPU (no GPU needed). The reported results
were produced by running the search on a CPU and every later step on NVIDIA T4 GPUs
with Modal (`cloud/modal_run.py`, about 1 hour with the 8 steps in parallel):

```bash
modal run --detach cloud/modal_run.py --run run2
modal volume get exon-cnn-pso-results run2 ./results_modal
```

TensorFlow op determinism is enabled, so GPU runs repeat exactly; a CPU run gives
slightly different numbers (different floating-point summation order). The individual
experiments are:

| Script | Output | Purpose |
|---|---|---|
| `experiments/e1_leakage.py A` | `results/leakage/part_A_original_pipeline.json` | Re-run of the original pipeline |
| `experiments/e1_leakage.py B` | `results/leakage/part_B_protocols.json` | Same model, three evaluation protocols |
| `experiments/e2_architecture_search.py pso\|random` | `results/search/` | PSO search and random-search control |
| `experiments/e3_final_evaluation.py pso\|random\|default` | `results/final/` | CV, generalisation gap, held-out test |
| `experiments/e4_imbalance_and_ablation.py imbalance\|ablation` | `results/comparisons/` | Imbalance methods, ablation |
| `experiments/e5_baselines_and_window.py baselines\|window` | `results/comparisons/` | k-mer baselines, window size |
| `experiments/e6_analyses.py` | `results/analyses/analyses.json` | Exon length, boundaries, filters, speed |
| `experiments/make_report.py` | `results/tables/`, `results/figures/` | Tables and figures |

Set `EXON_SMOKE=1 EXON_RESULTS=/tmp/smoke` to run every script in a few minutes
with tiny settings (for checking the code only).

## Layout

```
config.json          all settings used for the revision
data/                extractor (windows + labels), preprocessor (one-hot, resampling), splits, genbank/
model/               cnn.py (architecture), optimizer.py (PSO and random search)
training/trainer.py  fitting with early stopping, metrics
experiments/         one script per experiment + report and figure scripts
results/             every output of the revision (JSON, logs, tables, figures, final model)
archive/             outputs and code of the original submission, unchanged
```
