# experiments/e5_baselines_and_window.py
"""Non-deep-learning baselines and window-size sensitivity, under the revised protocol.

baselines: k-mer frequency (k = 1..6) features with logistic regression, and
           k <= 4 features with gradient boosting.
window:    the default (unsearched) CNN with 100, 200 and 300 bp windows; development
           genes only (gene-grouped CV), so the test genes play no part.

Usage: python experiments/e5_baselines_and_window.py baselines|window
"""
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import build_dataset, cross_validate, dev_folds, load_config, save_json, setup, summarise
from model.cnn import DEFAULT_PARAMS, ExonCNN
from training.trainer import compute_metrics

part = sys.argv[1] if len(sys.argv) > 1 else "baselines"
log = setup(f"e5_{part}")
cfg = load_config()
seed, tcfg = cfg["random_state"], cfg["training"]

if part == "window":
    out = {}
    for w in (100, 200, 300):
        ds = build_dataset(cfg, window_size=w)
        cnn = ExonCNN((w, cfg["data"]["one_hot_channels"]), l2=tcfg["l2"])
        cv = cross_validate(ds, dev_folds(ds, tcfg["cv_folds"], seed), cnn.build_model, DEFAULT_PARAMS,
                            "smote", tcfg, seed, log)
        out[str(w)] = {"windows": int(len(ds["y"])), "positive_fraction": float(ds["y"].mean()),
                       "cv_val_summary": cv["val_summary"]}
        log.info(f"W={w}: CV AUPRC {cv['val_summary']['auprc']['mean']:.4f}")
    save_json(out, "comparisons", "window_size.json")
    sys.exit(0)

ds = build_dataset(cfg)
X, y = ds["X"], ds["y"]


def kmer_features(X, kmax):
    """Normalised k-mer counts for k = 1..kmax from the one-hot windows."""
    idx = X.argmax(-1) + np.where(X.sum(-1) == 0, -10 ** 6, 0)   # ambiguous base -> invalid
    feats = []
    for k in range(1, kmax + 1):
        L = idx.shape[1] - k + 1
        code = np.zeros((idx.shape[0], L), dtype=np.int64)
        valid = np.ones((idx.shape[0], L), dtype=bool)
        for j in range(k):
            part_ = idx[:, j:j + L]
            valid &= part_ >= 0
            code = code * 4 + np.clip(part_, 0, 3)
        counts = np.zeros((idx.shape[0], 4 ** k), dtype=np.float32)
        rows = np.repeat(np.arange(idx.shape[0]), L).reshape(idx.shape[0], L)
        np.add.at(counts, (rows[valid], code[valid]), 1)
        feats.append(counts / np.maximum(1, counts.sum(1, keepdims=True)))
    return np.hstack(feats)


models = {
    "kmer1-6_logistic_regression": (6, lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000))),
    "kmer1-4_gradient_boosting": (4, lambda: HistGradientBoostingClassifier(
        class_weight="balanced", max_iter=300, learning_rate=0.1, random_state=seed)),
}
folds = dev_folds(ds, tcfg["cv_folds"], seed)
out = {}
for name, (kmax, make) in models.items():
    F = kmer_features(X, kmax)
    fold_val = []
    for tr, va in folds:
        clf = make().fit(F[tr], y[tr])
        fold_val.append(compute_metrics(y[va], clf.predict_proba(F[va])[:, 1]))
    clf = make().fit(F[ds["dev_idx"]], y[ds["dev_idx"]])
    out[name] = {"n_features": int(F.shape[1]), "cv_val_summary": summarise(fold_val),
                 "test": compute_metrics(y[ds["test_idx"]], clf.predict_proba(F[ds["test_idx"]])[:, 1])}
    log.info(f"{name}: CV AUPRC {out[name]['cv_val_summary']['auprc']['mean']:.4f} "
             f"test AUPRC {out[name]['test']['auprc']:.4f} F1 {out[name]['test']['f1']:.4f}")
save_json(out, "comparisons", "baselines.json")
