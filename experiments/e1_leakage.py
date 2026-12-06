# experiments/e1_leakage.py
"""How much of the originally reported performance came from data leakage?

Part A reproduces the original submission's pipeline exactly (100 bp windows,
majority labels from exon+CDS features, 5-channel one-hot, random window split,
SMOTE applied before 5-fold CV, 50 epochs, batch 32, no early stopping).

Part B fixes the architecture (the submitted PSO architecture) and the revised data,
and changes only the evaluation protocol:
  P1 window-level split, SMOTE before CV      (original protocol)
  P2 window-level split, SMOTE inside folds   (resampling leak removed)
  P3 gene-level split,   SMOTE inside folds   (revised protocol, no leakage)

Usage: python experiments/e1_leakage.py A|B
"""
import os
import sys

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from common import (ROOT, build_dataset, cross_validate, dev_folds, load_config, save_json,
                    setup, summarise)
from data.extractor import load_genes, make_windows
from data.preprocessor import encode_sequences, resample
from model.cnn import SUBMITTED_PARAMS, ExonCNN
from training.trainer import compute_metrics, fit_model, predict

part = sys.argv[1] if len(sys.argv) > 1 else "B"
log = setup(f"e1_leakage_{part}")
cfg = load_config()
seed = cfg["random_state"]
orig = cfg["training"]["original_regime"]


def window_overlap_fraction(starts_test, gene_test, starts_train, gene_train, window):
    """Fraction of test windows that share at least one nucleotide with a training window of the same gene."""
    train_by_gene = {}
    for g, s in zip(gene_train, starts_train):
        train_by_gene.setdefault(g, []).append(s)
    train_by_gene = {g: np.sort(v) for g, v in train_by_gene.items()}
    hits = 0
    for g, s in zip(gene_test, starts_test):
        arr = train_by_gene.get(g)
        if arr is not None and np.any(np.abs(arr - s) < window):
            hits += 1
    return hits / len(starts_test)


if part == "A":
    genes, skipped = load_genes(os.path.join(ROOT, cfg["data"]["genbank_dir"]), organism=None,
                                feature_types=("exon", "CDS"))
    seqs, y, gene_idx, centres = make_windows(genes, 100, 50, "majority")
    X = encode_sequences(seqs, 5)
    log.info(f"Original pipeline: {len(y)} windows, {y.sum()} positive")
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
    overlap = window_overlap_fraction(centres[te_idx], gene_idx[te_idx], centres[tr_idx], gene_idx[tr_idx], 100)
    X_tr, y_tr = resample(X[tr_idx], y[tr_idx], "smote", random_state=seed)   # SMOTE before CV (leak)
    cnn = ExonCNN((100, 5), l2=0)
    folds = []
    for f, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X_tr), 1):
        model, hist, _ = fit_model(cnn.build_model, SUBMITTED_PARAMS, X_tr[a], y_tr[a], X_tr[b], y_tr[b],
                                   "none", seed=seed + f, max_epochs=orig["epochs"], patience=None, batch_size=orig["batch_size"])
        folds.append({"fold": f, "train": compute_metrics(y_tr[a], predict(model, X_tr[a])),
                      "val": compute_metrics(y_tr[b], predict(model, X_tr[b])), "history": hist})
        log.info(f"A fold {f}: val AUC={folds[-1]['val']['auc']:.4f} F1={folds[-1]['val']['f1']:.4f}")
    # Final model as in the original trainer: all (SMOTE) training data, 10% validation split, test once.
    n_val = int(0.1 * len(y_tr))
    perm = np.random.default_rng(seed).permutation(len(y_tr))
    model, hist, _ = fit_model(cnn.build_model, SUBMITTED_PARAMS, X_tr[perm[n_val:]], y_tr[perm[n_val:]],
                               X_tr[perm[:n_val]], y_tr[perm[:n_val]], "none", seed=seed,
                               max_epochs=orig["epochs"], patience=None, batch_size=orig["batch_size"])
    test = compute_metrics(y[te_idx], predict(model, X[te_idx]))
    log.info(f"A test: AUC={test['auc']:.4f} F1={test['f1']:.4f}")
    save_json({"description": "Exact reproduction of the original submission pipeline",
               "windows": int(len(y)), "positives": int(y.sum()), "genes": len(genes),
               "test_windows_overlapping_a_training_window": overlap,
               "cv_val_summary": summarise([f["val"] for f in folds]),
               "cv_train_summary": summarise([f["train"] for f in folds]),
               "cv_folds": folds, "test": test, "final_history": hist},
              "leakage", "part_A_original_pipeline.json")
    sys.exit(0)

# ---------------- Part B ----------------
ds = build_dataset(cfg)
X, y, tcfg = ds["X"], ds["y"], cfg["training"]
cnn = ExonCNN((ds["window_size"], cfg["data"]["one_hot_channels"]), l2=tcfg["l2"])
results = {}

# Window-level split of all windows (same test size as the gene-level split).
all_idx = np.arange(len(y))
test_frac = len(ds["test_idx"]) / len(y)
w_dev, w_test = train_test_split(all_idx, test_size=test_frac, random_state=seed, stratify=y)
overlap = window_overlap_fraction(ds["centres"][w_test], ds["gene_idx"][w_test],
                                  ds["centres"][w_dev], ds["gene_idx"][w_dev], ds["window_size"])
overlap_gene = window_overlap_fraction(ds["centres"][ds["test_idx"]], ds["gene_idx"][ds["test_idx"]],
                                       ds["centres"][ds["dev_idx"]], ds["gene_idx"][ds["dev_idx"]],
                                       ds["window_size"])


def final_test(dev_idx, test_idx, imbalance_before, es_split=None):
    """Train on dev (10% early-stopping split drawn the same way as the protocol), test once."""
    if imbalance_before:
        Xd, yd = resample(X[dev_idx], y[dev_idx], "smote", random_state=seed)
        perm = np.random.default_rng(seed).permutation(len(yd))
        n_val = len(yd) // 8
        model, _, _ = fit_model(cnn.build_model, SUBMITTED_PARAMS, Xd[perm[n_val:]], yd[perm[n_val:]],
                                Xd[perm[:n_val]], yd[perm[:n_val]], "none", seed=seed,
                                max_epochs=tcfg["max_epochs"], patience=tcfg["patience"],
                                batch_size=tcfg["batch_size"])
    else:
        a, b = es_split(dev_idx)
        model, _, _ = fit_model(cnn.build_model, SUBMITTED_PARAMS, X[a], y[a], X[b], y[b], "smote",
                                seed=seed, max_epochs=tcfg["max_epochs"], patience=tcfg["patience"],
                                batch_size=tcfg["batch_size"])
    return compute_metrics(y[test_idx], predict(model, X[test_idx]))


def window_es_split(dev_idx):
    perm = np.random.default_rng(seed).permutation(dev_idx)
    return perm[len(perm) // 8:], perm[:len(perm) // 8]


def gene_es_split(dev_idx):
    from data.splits import group_kfold
    a, b = group_kfold(y[dev_idx], ds["groups"][dev_idx], 8, seed)[0]
    return dev_idx[a], dev_idx[b]


# P1: window split, SMOTE before CV.
Xd, yd = resample(X[w_dev], y[w_dev], "smote", random_state=seed)
p1_folds = []
for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xd, yd), 1):
    # Early stopping on a window-level eighth of the training fold (as in P2), so that P1 and P2
    # differ only in where SMOTE is applied; the validation fold is used only for scoring.
    perm = np.random.default_rng(seed + f).permutation(a)
    a_fit, a_es = perm[len(perm) // 8:], perm[:len(perm) // 8]
    model, hist, _ = fit_model(cnn.build_model, SUBMITTED_PARAMS, Xd[a_fit], yd[a_fit], Xd[a_es], yd[a_es],
                               "none", seed=seed + f, max_epochs=tcfg["max_epochs"], patience=tcfg["patience"],
                               batch_size=tcfg["batch_size"])
    p1_folds.append({"fold": f, "val": compute_metrics(yd[b], predict(model, Xd[b])),
                     "train": compute_metrics(yd[a_fit], predict(model, Xd[a_fit]))})
    log.info(f"P1 fold {f}: val AUPRC={p1_folds[-1]['val']['auprc']:.4f} F1={p1_folds[-1]['val']['f1']:.4f}")


results["P1_window_split_smote_before_cv"] = {
    "cv_val_summary": summarise([f["val"] for f in p1_folds]),
    "cv_train_summary": summarise([f["train"] for f in p1_folds]),
    "test": final_test(w_dev, w_test, True), "test_windows_overlapping_training": overlap}
log.info(f"P1 test: {results['P1_window_split_smote_before_cv']['test']['auprc']:.4f}")

# P2: window split, SMOTE inside folds.
p2_folds = [(w_dev[a], w_dev[b]) for a, b in
            StratifiedKFold(5, shuffle=True, random_state=seed).split(w_dev, y[w_dev])]
cv = cross_validate(ds, p2_folds, cnn.build_model, SUBMITTED_PARAMS, "smote", tcfg, seed, log,
                    es_split="window")
results["P2_window_split_smote_in_fold"] = {
    "cv_val_summary": cv["val_summary"], "cv_train_summary": cv["train_summary"],
    "test": final_test(w_dev, w_test, False, window_es_split), "test_windows_overlapping_training": overlap}
log.info(f"P2 test: {results['P2_window_split_smote_in_fold']['test']['auprc']:.4f}")

# P3: gene split, SMOTE inside folds (revised protocol). Early-stopping split is by gene too.
cv = cross_validate(ds, dev_folds(ds, tcfg["cv_folds"], seed), cnn.build_model, SUBMITTED_PARAMS,
                    "smote", tcfg, seed, log)
results["P3_gene_split_smote_in_fold"] = {
    "cv_val_summary": cv["val_summary"], "cv_train_summary": cv["train_summary"],
    "test": final_test(ds["dev_idx"], ds["test_idx"], False, gene_es_split),
    "test_windows_overlapping_training": overlap_gene}
log.info(f"P3 test: {results['P3_gene_split_smote_in_fold']['test']['auprc']:.4f}")

save_json({"description": "Same data and architecture, only the evaluation protocol changes",
           "architecture": SUBMITTED_PARAMS, "protocols": results}, "leakage", "part_B_protocols.json")
