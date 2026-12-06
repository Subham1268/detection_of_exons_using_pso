# experiments/e4_imbalance_and_ablation.py
"""Imbalance-handling comparison and component ablation, under the revised protocol.

Every configuration gets gene-grouped 5-fold CV on the development genes (used to
compare configurations) and one final model evaluated on the held-out test genes
(reported for transparency; it was not used to choose anything).

Usage: python experiments/e4_imbalance_and_ablation.py imbalance|ablation
"""
import sys

from common import (build_dataset, cross_validate, dev_folds, load_config, load_json, save_json,
                    setup)
from data.splits import group_kfold
from model.cnn import DEFAULT_PARAMS, ExonCNN
from training.trainer import compute_metrics, fit_model, predict

part = sys.argv[1] if len(sys.argv) > 1 else "imbalance"
log = setup(f"e4_{part}")
cfg = load_config()
seed, tcfg = cfg["random_state"], cfg["training"]
pso_params = load_json("search", "pso_result.json")["best_params"]

ds = build_dataset(cfg)
X, y = ds["X"], ds["y"]
cnn = ExonCNN((ds["window_size"], cfg["data"]["one_hot_channels"]), l2=tcfg["l2"])
folds = dev_folds(ds, tcfg["cv_folds"], seed)
dev, test = ds["dev_idx"], ds["test_idx"]
a, b = group_kfold(y[dev], ds["groups"][dev], tcfg["early_stopping_val_fraction_folds"], seed)[0]
fit_idx, es_idx = dev[a], dev[b]

if part == "imbalance":
    configs = [(m, pso_params, m) for m in
               ("none", "class_weight", "focal_loss", "random_oversampling", "smote",
                "borderline_smote", "adasyn")]
else:
    configs = [("baseline_cnn", DEFAULT_PARAMS, "none"),
               ("baseline_cnn+smote", DEFAULT_PARAMS, "smote"),
               ("pso_cnn", pso_params, "none"),
               ("pso_cnn+smote", pso_params, "smote")]

results = {}
for name, params, imbalance in configs:
    log.info(f"=== {name} ===")
    cv = cross_validate(ds, folds, cnn.build_model, params, imbalance, tcfg, seed, log)
    model, hist, n_fit = fit_model(cnn.build_model, params, X[fit_idx], y[fit_idx], X[es_idx], y[es_idx],
                                   imbalance, seed=seed, max_epochs=tcfg["max_epochs"],
                                   patience=tcfg["patience"], batch_size=tcfg["batch_size"])
    results[name] = {"params": params, "imbalance": imbalance,
                     "cv_val_summary": cv["val_summary"], "cv_train_summary": cv["train_summary"],
                     "test": compute_metrics(y[test], predict(model, X[test])),
                     "final_epochs": len(hist["loss"])}
    s = cv["val_summary"]
    log.info(f"{name}: CV AUPRC {s['auprc']['mean']:.4f} F1 {s['f1']['mean']:.4f} | "
             f"test F1 {results[name]['test']['f1']:.4f}")
save_json(results, "comparisons", f"{part}.json")
