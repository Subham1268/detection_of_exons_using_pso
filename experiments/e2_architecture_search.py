# experiments/e2_architecture_search.py
"""PSO architecture search (and a random-search control with the same budget).

Only development genes are used. Candidates are trained on the inner-training genes
(with SMOTE) and scored by AUPRC on separate inner-validation genes. Test genes are
never loaded into this script's training or scoring.

Usage: python experiments/e2_architecture_search.py pso|random
"""
import os
import sys

import numpy as np
import pandas as pd

from common import build_dataset, dev_folds, load_config, save_json, setup, METRICS, describe
from model.cnn import ExonCNN
from model.optimizer import pso_search, random_search
from training.trainer import fit_model, predict
from sklearn.metrics import average_precision_score

method = sys.argv[1] if len(sys.argv) > 1 else "pso"
log = setup(f"e2_search_{method}")
cfg = load_config()
pcfg, seed = cfg["pso"], cfg["random_state"]

ds = build_dataset(cfg)
X, y = ds["X"], ds["y"]
inner_train, inner_val = dev_folds(ds, pcfg["inner_val_folds"], seed)[0]
assert not np.isin(ds["gene_idx"][inner_val], ds["gene_idx"][inner_train]).any()
assert not np.isin(np.concatenate([inner_train, inner_val]), ds["test_idx"]).any()
log.info(f"Search on {len(inner_train)} inner-train / {len(inner_val)} inner-val windows; "
         f"{len(ds['test_idx'])} test windows untouched")

cnn = ExonCNN((ds["window_size"], cfg["data"]["one_hot_channels"]), l2=cfg["training"]["l2"])


def score(params):
    model, _, _ = fit_model(cnn.build_model, params, X[inner_train], y[inner_train],
                            X[inner_val], y[inner_val], cfg["imbalance"]["method"], seed=seed,
                            max_epochs=pcfg["max_epochs"], patience=pcfg["patience"],
                            batch_size=cfg["training"]["batch_size"])
    return average_precision_score(y[inner_val], predict(model, X[inner_val]))


budget = pcfg["n_particles"] * pcfg["n_iterations"]
if method == "pso":
    best, best_score, slog, curve = pso_search(score, pcfg["n_particles"], pcfg["n_iterations"], seed,
                                               {k: pcfg[k] for k in ("c1", "c2", "w")})
else:
    best, best_score, slog, curve = random_search(score, budget, seed)

os.makedirs(f"{METRICS}/search", exist_ok=True)
pd.DataFrame(slog.records).to_csv(f"{METRICS}/search/{method}_all_candidates.csv", index=False)
save_json({"method": method, "budget_evaluations": budget, "best_params": best,
           "best_inner_val_auprc": best_score, "best_so_far_curve": curve,
           "inner_train_windows": int(len(inner_train)), "inner_val_windows": int(len(inner_val)),
           "dataset": {k: v for k, v in describe(ds).items() if k != "test_accessions"}},
          "search", f"{method}_result.json")
log.info(f"Best ({method}): AUPRC={best_score:.4f} {best}")
