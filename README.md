# Detection of Exons Using Particle Swarm Optimization (PSO)

A hybrid computational biology framework that optimizes a Convolutional Neural Network (CNN) architecture using Particle Swarm Optimization (PSO) to classify genomic windows as coding (exon) or non-coding in eukaryotic genes. This repository contains the code, data and outputs behind the **revised** manuscript "Exon-CNN-PSO" (Scientific Reports, major revision); every number, table and figure in it is produced by the scripts below and stored in `output/`.

> **What changed since the original submission.** The original pipeline split overlapping windows at random and applied SMOTE before cross-validation, so near-identical and synthetic windows appeared on both sides of the split. Its outputs are kept unchanged in `archive/original_submission_output/`. The revised pipeline splits by gene, applies SMOTE only to training data, runs the PSO search on development genes only, and evaluates once on 39 held-out test genes. See `REVISION_NOTES.md` for the full list of changes.

### 📂 Project Structure

```
├── config.json          # All settings: data, PSO swarm, CNN search space, training
├── main.py              # Central pipeline execution script (runs every experiment in order)
├── run_all.sh           # Same pipeline as a shell script, with one log per step
├── requirements.txt     # Python environment dependency specifications
├── data/                # Modular data management scripts
│   ├── downloader.py    # Automated download of NCBI GenBank records
│   ├── extractor.py     # CDS coordinate parser, 200-bp windows and centre labels
│   ├── preprocessor.py  # One-hot encoding and training-only resampling (SMOTE etc.)
│   └── splits.py        # Gene-level (similarity-grouped) train/test splits
├── model/               # Swarm optimization and deep learning architectures
│   ├── cnn.py           # 1D-CNN builder for sequence classification
│   └── optimizer.py     # PSO and random-search architecture search
├── genbank_files/       # Local repository of reference .gb records (293 accessions)
├── training/            # Model calibration routines
│   └── trainer.py       # Fitting with early stopping, evaluation metrics
├── utils/               # Project logging and system configuration loaders
│   ├── config.py
│   └── logger.py
├── experiments/         # One script per experiment of the revised manuscript
├── cloud/               # modal_run.py: runs the experiments on cloud GPUs
├── archive/             # Outputs and code of the original submission, unchanged
└── output/              # All generated assets
    ├── logs/            # Execution logs of every step
    ├── metrics/         # Cross-validation, test-set and comparison results (JSON/CSV), tables
    ├── models/          # Serialized Keras model weights (.keras)
    └── plots/           # Figures: workflow, ROC/PR curves, confusion matrix, learning curves
```

### 🚀 Getting Started

#### 1. Prerequisites

Use Python 3.11. It is highly recommended to work within an isolated venv or Conda environment.

#### 2. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/Subham1268/detection_of_exons_using_pso.git
cd detection_of_exons_using_pso
pip install -r requirements.txt
```

#### 3. Configuration

All settings are in `config.json`:

- **Data:** GenBank folder (`genbank_files`), window length (200 bp), step (50 bp), labels, gene-similarity thresholds and test-set size.
- **PSO swarm:** 8 particles × 8 iterations, inertia weight (w = 0.7) and cognitive/social coefficients (c₁ = c₂ = 1.5); fitness is AUPRC on inner-validation development genes.
- **CNN search space:** number of convolutional layers, filters, kernel and pool sizes, dense units, dropout and learning rate.
- **Training:** 5-fold gene-grouped cross-validation, batch size 128, early stopping (patience 5) on held-out genes, L2 penalty 10⁻⁴, five final seeds.

#### 4. Running the Pipeline

Run every experiment (architecture search, cross-validation, final test evaluation, comparisons, analyses, tables and figures):

```bash
python main.py            # or: bash run_all.sh
```

This takes 4–6 hours on a 10-core CPU. The reported results were produced by running the search on a CPU and every later step on NVIDIA T4 GPUs with [Modal](https://modal.com) (about 1 hour, steps in parallel):

```bash
modal run --detach cloud/modal_run.py --run run2
modal volume get exon-cnn-pso-results run2 ./output_modal
```

TensorFlow op determinism is enabled, so GPU runs repeat exactly; a CPU run gives slightly different numbers (different floating-point summation order). Set `EXON_SMOKE=1 EXON_RESULTS=/tmp/smoke` to run every script in a few minutes with tiny settings (for checking the code only).

| Script | Output | Purpose |
|---|---|---|
| `experiments/e1_leakage.py A` | `output/metrics/leakage/part_A_original_pipeline.json` | Re-run of the original pipeline |
| `experiments/e1_leakage.py B` | `output/metrics/leakage/part_B_protocols.json` | Same model, three evaluation protocols |
| `experiments/e2_architecture_search.py pso\|random` | `output/metrics/search/` | PSO search and random-search control |
| `experiments/e3_final_evaluation.py pso\|random\|default` | `output/metrics/final/`, `output/models/` | CV, generalisation gap, held-out test |
| `experiments/e4_imbalance_and_ablation.py imbalance\|ablation` | `output/metrics/comparisons/` | Imbalance methods, ablation |
| `experiments/e5_baselines_and_window.py baselines\|window` | `output/metrics/comparisons/` | k-mer baselines, window size |
| `experiments/e6_analyses.py` | `output/metrics/analyses/analyses.json` | Exon length, boundaries, filters, speed |
| `experiments/make_report.py` | `output/metrics/tables/`, `output/plots/` | Tables and figures |

### 📊 Results and Outputs

All results are written to the `output/` directory:

- **Performance tracking:** execution logs of every step are in `output/logs/`.
- **Metrics:** cross-validation, held-out test and comparison results are in `output/metrics/` (e.g. `output/metrics/final/final_evaluation_pso.json`); the manuscript tables are in `output/metrics/tables/`.
- **Serialized weights:** the final model is `output/models/final_model_seed1.keras`.
- **Plots:** all figures are in `output/plots/`.

On the 39 held-out test genes, Exon-CNN-PSO reaches AUROC 0.933 ± 0.004, AUPRC 0.794 ± 0.009, and F1 0.708 ± 0.009 / MCC 0.657 ± 0.013 at a threshold chosen on validation genes (mean ± SD over five training seeds).
