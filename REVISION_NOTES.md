# Revision notes (October 2026)

This file documents every change between the original submission and the revision,
so that the manuscript, the response letter and this repository can be checked
against each other.

## 1. Problems found in the original pipeline

| # | Problem | Where | Effect |
|---|---|---|---|
| 1 | Windows of 100 bp taken every 50 bp were split **at random**, so a test window shared 50 bp with up to two training windows from the same gene | `data/preprocessor.py` (old), `train_test_split` on windows | Test and CV windows were near-copies of training windows |
| 2 | **SMOTE was applied before cross-validation**, so synthetic windows interpolated from a validation window's neighbours were in the training folds, and validation folds were balanced and partly synthetic | `prepare_data()` → `train_with_cross_validation()` (old) | CV AUROC 0.96 / F1 0.91 vs held-out AUROC 0.78 / F1 0.49 in the original outputs |
| 3 | PSO fitness, cross-validation and final training all used the same SMOTE-balanced training windows; there was no data that the search had not seen except the final test windows, and those were never reported | `main.py` (old) | Selection and assessment were not separated |
| 4 | Fixed 50 epochs, no early stopping, `ModelCheckpoint` selecting the best epoch **on the validation fold** | `training/trainer.py` (old) | Large train/validation gap; CV estimate optimistic |
| 5 | Two PSO implementations (`model/optimizer.py`, `model/pso_optimize.py`) with different budgets (20 vs 10 iterations) | `model/` | Unclear which produced Table 2 |
| 6 | Positive label from `exon` **or** `CDS` features, so UTR exons counted as coding in some records | `data/extractor.py` (old) | Label inconsistent across records |
| 7 | Two records that are not human genes (`M18006`, bacterial 50 bp; `Z46254`, organism unknown) | data | Excluded |

## 2. Manuscript statements that did not match the code or outputs

| Manuscript (original) | Repository (original) | Revision |
|---|---|---|
| Window W = 200 bp, step 50 | 100 bp, step 50 | 200 bp, step 50 (as described) |
| Label = centre nucleotide in an exon | ≥50% of the window in an exon/CDS | Centre nucleotide in a CDS segment (as described) |
| 4-dimensional one-hot | 5 channels (A,C,G,T,N) | 4 channels; N = all-zero (as described) |
| SMOTE only on training folds, no leakage | SMOTE before the CV split | SMOTE only on training data, after every split |
| 10-fold CV | 5-fold CV | 5-fold gene-grouped CV + held-out test genes |
| 70/15/15 split | 80/20 window split | 252 development / 39 test genes (gene-level) |
| Batch 128, patience 15 | Batch 32, no early stopping | Batch 128, early stopping patience 5 on held-out genes |
| GENSCAN dataset, 380 genes (238 multi-exon, 142 single-exon) | 295 accessions in `config.json`, 293 retrieved | 291 human genes (181 with >1 coding segment, 110 with 1) |
| NVIDIA RTX 3090 | All logs: "No GPU available. Using CPU" | Search on Apple M4 CPU (10 cores); all other experiments on NVIDIA T4 GPUs (Modal), deterministic ops |
| Table 1: CV AUROC 0.9525, F1 0.8916 | `evaluation_metrics.json`: AUROC 0.9587, F1 0.9067; test AUROC 0.784, F1 0.488 | Replaced by results from this repository |
| Figure 3(B), final model: "minimal misclassification" | `final_model_metrics.json`: 689 FP vs 453 TP | Replaced |

## 3. Results in the original manuscript with no code or output in the repository

Tables 3 (Focal loss / ADASYN / Borderline-SMOTE), 4 (ablation), 5 (whole-chromosome
inference vs GENSCAN/AUGUSTUS), 6 (DNABERT, Nucleotide Transformer, AVOA-CNN,
Deep Splicer, "Base paper"), the micro-exon F1 of 0.835, the GT/AG motif analysis,
and the HMR195 and *Arabidopsis thaliana* evaluations.

In the revision:

* Tables 3 and 4 are **re-run** under the corrected protocol (`e4_imbalance_and_ablation.py`).
* The micro-exon and motif claims are replaced by analyses that are actually run
  (`e6_analyses.py`: recall by coding-segment length, first-layer filter motifs and
  their enrichment at coding boundaries).
* Table 5 is replaced by a measured CPU inference throughput; no comparison with GENSCAN or
  AUGUSTUS run times is made because those tools were not run.
* Table 6 and the HMR195 / *Arabidopsis* results are **removed**: no code, data or
  outputs exist for them. They are replaced by k-mer baselines and a random-search
  control evaluated on the same gene-level splits. If the authors hold the code and
  outputs for any removed experiment, it must be added to this repository and re-run
  with the gene-level protocol before it can be reported.

## 4. Correction and final re-run (December 2026)

* In an intermediate version of the revised code, `cross_validate()` used the validation
  fold for early stopping (and restored its best epoch) before scoring on that same fold.
  It now splits one eighth of each training fold off for early stopping (by gene; by
  window in the window-level protocols P1/P2 of `e1_leakage.py`). The validation fold
  only records learning curves (`HeldOutMonitor`) and is scored once.
* `training/trainer.py` enables `tf.config.experimental.enable_op_determinism()`, so a
  configuration trained with the same seed gives identical results on GPU in every
  script (e.g. the Exon-CNN-PSO rows of Tables 5–9).
* All experiments after the architecture search were re-run on NVIDIA T4 GPUs with
  `cloud/modal_run.py` (the search results in `output/metrics/search/` were reused). All
  numbers in the revised manuscript come from this run.

## 5. Things the authors must confirm (cannot be settled from the repository)

1. Whether the accession list is the GENSCAN learning set and why 295 of 380
   accessions are listed (the manuscript says 380 genes).
2. Whether any of the experiments in section 3 exist outside this repository.
3. The hardware statement: the search ran on an Apple M4 CPU and the final experiments on Modal T4 GPUs; the original submission's logs were CPU runs.
