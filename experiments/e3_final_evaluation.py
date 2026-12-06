# experiments/e3_final_evaluation.py
"""Independent evaluation of the selected architecture.

1. Gene-grouped 5-fold CV on the development genes (train vs validation, for the
   generalisation-gap analysis), with the revised training regime (early stopping
   on gene-held-out validation + L2) and with the original regime (fixed 50 epochs,
   no early stopping, no L2).
2. Final models (5 seeds) trained on the development genes and evaluated ONCE on the
   held-out test genes. The decision threshold is 0.5; an F1-optimal threshold chosen
   on the early-stopping validation genes is reported separately.

The same final protocol is applied to the random-search architecture and to the
default (unsearched) architecture so all three can be compared on the test genes.

Usage: python experiments/e3_final_evaluation.py pso|random|default
"""
import os
import sys

import numpy as np

from common import (METRICS, MODELS, build_dataset, cross_validate, describe, dev_folds, load_config,
                    load_json, save_json, setup, summarise)
from data.splits import group_kfold
from model.cnn import DEFAULT_PARAMS, ExonCNN
from training.trainer import best_f1_threshold, compute_metrics, fit_model, predict

which = sys.argv[1] if len(sys.argv) > 1 else "pso"
log = setup(f"e3_final_{which}")
cfg = load_config()
seed, tcfg = cfg["random_state"], cfg["training"]
params = DEFAULT_PARAMS if which == "default" else load_json("search", f"{which}_result.json")["best_params"]
log.info(f"Architecture ({which}): {params}")

ds = build_dataset(cfg)
X, y = ds["X"], ds["y"]
shape = (ds["window_size"], cfg["data"]["one_hot_channels"])
cnn = ExonCNN(shape, l2=tcfg["l2"])
out = {"architecture_source": which, "params": params, "dataset": describe(ds)}

# 1. Cross-validation on development genes.
folds = dev_folds(ds, tcfg["cv_folds"], seed)
cv = cross_validate(ds, folds, cnn.build_model, params, "smote", tcfg, seed, log)
out["cv_revised_regime"] = {k: cv[k] for k in ("val_summary", "train_summary", "folds")}
os.makedirs(os.path.join(METRICS, "final"), exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
if which == "pso":
    np.save(os.path.join(METRICS, "final", "cv_oof.npy"), np.vstack([cv["oof_indices"], cv["oof_prob"]]))
    cnn_orig = ExonCNN(shape, l2=0)
    cv_o = cross_validate(ds, folds, cnn_orig.build_model, params, "smote", tcfg, seed, log,
                          patience=None, max_epochs=tcfg["original_regime"]["epochs"],
                          batch_size=tcfg["original_regime"]["batch_size"])
    out["cv_original_regime"] = {k: cv_o[k] for k in ("val_summary", "train_summary", "folds")}

# 2. Final models on all development genes, tested once on the test genes.
dev, test = ds["dev_idx"], ds["test_idx"]
a, b = group_kfold(y[dev], ds["groups"][dev], tcfg["early_stopping_val_fraction_folds"], seed)[0]
fit_idx, es_idx = dev[a], dev[b]
seeds_out, test_probs = [], []
for s in tcfg["final_seeds"]:
    model, hist, n_fit = fit_model(cnn.build_model, params, X[fit_idx], y[fit_idx], X[es_idx], y[es_idx],
                                   "smote", seed=s, max_epochs=tcfg["max_epochs"],
                                   patience=tcfg["patience"], batch_size=tcfg["batch_size"])
    p_es, p_test = predict(model, X[es_idx]), predict(model, X[test])
    thr = best_f1_threshold(y[es_idx], p_es)
    seeds_out.append({"seed": s, "epochs_run": len(hist["loss"]), "best_epoch": hist["best_epoch"],
                      "history": hist, "train": compute_metrics(y[fit_idx], predict(model, X[fit_idx])),
                      "early_stopping_val": compute_metrics(y[es_idx], p_es),
                      "test_at_0.5": compute_metrics(y[test], p_test),
                      "validation_chosen_threshold": thr,
                      "test_at_val_threshold": compute_metrics(y[test], p_test, thr)})
    test_probs.append(p_test)
    log.info(f"seed {s}: test AUPRC={seeds_out[-1]['test_at_0.5']['auprc']:.4f} "
             f"F1@0.5={seeds_out[-1]['test_at_0.5']['f1']:.4f} F1@{thr:.2f}={seeds_out[-1]['test_at_val_threshold']['f1']:.4f}")
    if which == "pso" and s == tcfg["final_seeds"][0]:
        model.save(os.path.join(MODELS, "final_model_seed1.keras"))

ensemble = np.mean(test_probs, axis=0)
out["test"] = {
    "n_test_genes": int(len(ds["test_genes"])),
    "per_seed": seeds_out,
    "summary_at_0.5": summarise([r["test_at_0.5"] for r in seeds_out]),
    "summary_at_val_threshold": summarise([r["test_at_val_threshold"] for r in seeds_out]),
    "train_summary": summarise([r["train"] for r in seeds_out]),
    "ensemble_at_0.5": compute_metrics(y[test], ensemble),
}
if which == "pso":
    np.save(os.path.join(METRICS, "final", "test_probs_per_seed.npy"), np.array(test_probs))
    np.save(os.path.join(METRICS, "final", "test_indices.npy"), test)
save_json(out, "final", f"final_evaluation_{which}.json")
s = out["test"]["summary_at_0.5"]
log.info(f"TEST ({which}): AUC {s['auc']['mean']:.4f}±{s['auc']['sd']:.4f} AUPRC {s['auprc']['mean']:.4f} "
         f"F1 {s['f1']['mean']:.4f}±{s['f1']['sd']:.4f}")
