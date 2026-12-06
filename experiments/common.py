# experiments/common.py
"""Builds the revised dataset and the fixed gene-level splits used by every experiment."""
import json
import logging
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.extractor import load_genes, make_windows  # noqa: E402
from data.preprocessor import encode_sequences  # noqa: E402
from data.splits import group_kfold, holdout_test_groups, similarity_groups  # noqa: E402

RESULTS = os.environ.get("EXON_RESULTS", os.path.join(ROOT, "output"))
METRICS = os.path.join(RESULTS, "metrics")   # JSON / CSV / NumPy results and tables
MODELS = os.path.join(RESULTS, "models")     # saved Keras models
PLOTS = os.path.join(RESULTS, "plots")       # figures
SMOKE = os.environ.get("EXON_SMOKE") == "1"   # tiny settings, only for testing the scripts


def setup(name: str):
    os.makedirs(os.path.join(RESULTS, "logs"), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(os.path.join(RESULTS, "logs", f"{name}.log"), mode="w"),
                  logging.StreamHandler(sys.stdout)], force=True)
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("pyswarms").setLevel(logging.WARNING)
    return logging.getLogger(name)


def load_config():
    with open(os.path.join(ROOT, "config.json")) as f:
        cfg = json.load(f)
    if SMOKE:
        cfg["training"].update({"max_epochs": 1, "final_seeds": [1, 2], "cv_folds": 2,
                                "original_regime": {"epochs": 1, "batch_size": 32}})
        cfg["pso"].update({"n_particles": 2, "n_iterations": 1, "max_epochs": 1})
    return cfg


def save_json(obj, *path):
    full = os.path.join(METRICS, *path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        json.dump(obj, f, indent=2)
    return full


def load_json(*path):
    with open(os.path.join(METRICS, *path)) as f:
        return json.load(f)


def build_dataset(cfg, window_size=None, label_mode=None, channels=None):
    """Return a dict with windows, labels, gene/group ids and the fixed dev/test split.

    The split is defined on similarity groups of genes and is identical for every
    window size / labelling variant, because it depends only on the genes.
    """
    d = cfg["data"]
    window_size = window_size or d["window_size"]
    label_mode = label_mode or d["label_mode"]
    channels = channels or d["one_hot_channels"]

    genes, skipped = load_genes(os.path.join(ROOT, d["genbank_dir"]), d["organism"],
                                tuple(d["coding_features"]))
    sim = d["similarity"]
    gene_groups, merged = similarity_groups(genes, sim["k"], sim["cds_threshold"],
                                            sim["genomic_threshold"])
    seqs, y, gene_idx, centres = make_windows(genes, window_size, d["step_size"], label_mode)
    X = encode_sequences(seqs, channels)
    groups = gene_groups[gene_idx]

    # The test genes are chosen once, from the revised (200 bp, centre-label) windows,
    # and then reused for every variant so all results refer to the same genes.
    ref_seqs, ref_y, ref_gene_idx, _ = make_windows(genes, d["window_size"], d["step_size"], d["label_mode"])
    _, ref_test = holdout_test_groups(ref_y, gene_groups[ref_gene_idx], d["test_fraction_folds"],
                                      cfg["random_state"])
    test_genes = np.unique(ref_gene_idx[ref_test])
    is_test = np.isin(gene_idx, test_genes)
    dev_idx, test_idx = np.where(~is_test)[0], np.where(is_test)[0]
    return {
        "genes": genes, "skipped": skipped, "merged_pairs": merged, "gene_groups": gene_groups,
        "X": X, "y": y, "gene_idx": gene_idx, "groups": groups, "centres": centres,
        "dev_idx": dev_idx, "test_idx": test_idx, "test_genes": test_genes,
        "window_size": window_size, "label_mode": label_mode,
    }


def dev_folds(ds, n_folds, seed):
    """Gene-grouped folds over the development windows (indices into ds arrays)."""
    dev = ds["dev_idx"]
    return [(dev[a], dev[b]) for a, b in group_kfold(ds["y"][dev], ds["groups"][dev], n_folds, seed)]


def describe(ds):
    y, dev, test = ds["y"], ds["dev_idx"], ds["test_idx"]
    n_dev_genes = len(np.unique(ds["gene_idx"][dev]))
    return {
        "genes_used": len(ds["genes"]), "genes_skipped": ds["skipped"],
        "similarity_groups": int(ds["gene_groups"].max() + 1),
        "similar_gene_pairs": len(ds["merged_pairs"]),
        "window_size": ds["window_size"], "label_mode": ds["label_mode"],
        "windows_total": int(len(y)), "positive_total": int(y.sum()),
        "positive_fraction": round(float(y.mean()), 4),
        "dev_genes": n_dev_genes, "test_genes": int(len(ds["test_genes"])),
        "dev_windows": int(len(dev)), "dev_positive": int(y[dev].sum()),
        "test_windows": int(len(test)), "test_positive": int(y[test].sum()),
        "test_accessions": sorted(ds["genes"][i].accession for i in ds["test_genes"]),
    }


METRIC_KEYS = ("auc", "auprc", "accuracy", "precision", "recall", "specificity", "f1", "mcc")


def summarise(metric_list):
    """Mean and sample SD of each metric over folds / seeds."""
    out = {}
    for k in METRIC_KEYS:
        vals = np.array([m[k] for m in metric_list], dtype=float)
        out[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return out


def gene_es_split(ds, train_idx, n_folds, seed):
    """Split a training fold by gene into (fit, early-stopping) parts (about 1/n_folds of genes)."""
    a, b = group_kfold(ds["y"][train_idx], ds["groups"][train_idx], n_folds, seed)[0]
    return train_idx[a], train_idx[b]


def window_es_split(train_idx, n_folds, seed):
    """Random window-level (fit, early-stopping) split; only for the window-level protocols."""
    perm = np.random.default_rng(seed).permutation(train_idx)
    n = len(perm) // n_folds
    return perm[n:], perm[:n]


def cross_validate(ds, folds, build_model, params, imbalance, tcfg, seed=42, log=None,
                   patience="config", max_epochs=None, batch_size=None, es_split="gene"):
    """Train/evaluate one model per fold. Records train and validation metrics for the gap analysis.

    With early stopping, each training fold is split again (by gene, or by window when
    es_split="window" for the window-level protocols) into a fitting part and an
    early-stopping part. The fold's validation genes are used only for scoring, never for
    choosing the epoch. Their per-epoch loss/AUPRC is recorded for the learning curves only.
    Without early stopping (patience=None) the whole training fold is fitted for a fixed
    number of epochs.
    """
    from training.trainer import HeldOutMonitor, compute_metrics, fit_model, predict
    X, y = ds["X"], ds["y"]
    patience = tcfg["patience"] if patience == "config" else patience
    es_folds = tcfg["early_stopping_val_fraction_folds"]
    fold_results, oof = [], np.full(len(y), np.nan)
    for f, (tr, va) in enumerate(folds, 1):
        if patience is None:
            fit_idx, es_idx = tr, va          # no epoch selection: va only records the history
        elif es_split == "window":
            fit_idx, es_idx = window_es_split(tr, es_folds, seed + f)
        else:
            fit_idx, es_idx = gene_es_split(ds, tr, es_folds, seed + f)
        assert not np.isin(fit_idx, va).any()
        assert patience is None or not np.isin(es_idx, va).any()
        monitor = HeldOutMonitor(X[va], y[va])
        model, hist, n_fit = fit_model(build_model, params, X[fit_idx], y[fit_idx], X[es_idx], y[es_idx],
                                       imbalance, seed=seed + f, max_epochs=max_epochs or tcfg["max_epochs"],
                                       patience=patience, batch_size=batch_size or tcfg["batch_size"],
                                       extra_callbacks=[monitor])
        hist["fold_val_loss"], hist["fold_val_auprc"] = monitor.loss, monitor.auprc
        p_va = predict(model, X[va])
        oof[va] = p_va
        res = {"fold": f, "n_train_after_resampling": n_fit,
               "n_fit_windows": int(len(fit_idx)), "n_early_stopping_windows": int(len(es_idx)),
               "train": compute_metrics(y[fit_idx], predict(model, X[fit_idx])),
               "val": compute_metrics(y[va], p_va), "history": hist}
        fold_results.append(res)
        if log:
            log.info(f"fold {f}: train AUPRC={res['train']['auprc']:.4f} val AUPRC={res['val']['auprc']:.4f} "
                     f"val F1={res['val']['f1']:.4f} epochs={len(hist['loss'])}")
    return {
        "folds": fold_results,
        "val_summary": summarise([r["val"] for r in fold_results]),
        "train_summary": summarise([r["train"] for r in fold_results]),
        "oof_indices": np.concatenate([va for _, va in folds]).tolist(),
        "oof_prob": oof[np.concatenate([va for _, va in folds])].tolist(),
    }
