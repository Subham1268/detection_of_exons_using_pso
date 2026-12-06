# model/optimizer.py
"""Hyperparameter / architecture search with PSO (and random search as a control).

The search only ever sees development genes. Each candidate is trained on the
inner-training genes and scored on separate inner-validation genes; the held-out
test genes are not passed to this module at all.
"""
import logging
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pyswarms as ps

logger = logging.getLogger(__name__)

# Search space (one row per particle dimension).
#   n_conv_layers, filters x3, kernel x3, pool x3, dense_units, dropout, log10(learning rate)
LOWER = np.array([1, 16, 16, 16, 3, 3, 3, 2, 2, 2, 16, 0.1, -4.0])
UPPER = np.array([3, 128, 128, 128, 15, 15, 15, 4, 4, 4, 256, 0.6, -2.0])


def decode(particle: np.ndarray) -> Dict[str, Any]:
    p = np.clip(particle, LOWER, UPPER)
    n = int(np.rint(p[0]))
    return {
        "n_conv_layers": n,
        "filters": [int(np.rint(v)) for v in p[1:1 + n]],
        "kernel_sizes": [int(np.rint(v)) for v in p[4:4 + n]],
        "pool_sizes": [int(np.rint(v)) for v in p[7:7 + n]],
        "dense_units": [int(np.rint(p[10]))],
        "dropout_rate": round(float(p[11]), 4),
        "learning_rate": float(f"{10 ** p[12]:.6g}"),
    }


class SearchLog:
    """Records every candidate evaluated so the search can be reported in full."""

    def __init__(self, score_fn: Callable[[Dict[str, Any]], float]):
        self.score_fn = score_fn
        self.records: List[Dict[str, Any]] = []

    def evaluate(self, particle: np.ndarray, iteration: int, index: int) -> float:
        params = decode(particle)
        start = time.time()
        try:
            score = float(self.score_fn(params))
        except Exception as exc:  # an invalid architecture scores zero
            logger.warning(f"Candidate {params} failed: {exc}")
            score = 0.0
        self.records.append({"iteration": iteration, "particle": index, "score": score,
                             "seconds": round(time.time() - start, 1), **params})
        logger.info(f"iter {iteration} cand {index}: val AUPRC={score:.4f} {params}")
        return score


def pso_search(score_fn, n_particles: int, n_iterations: int, seed: int = 42,
               options: Dict[str, float] = None) -> Tuple[Dict[str, Any], float, SearchLog, List[float]]:
    """Maximise score_fn with global-best PSO. Returns best params, best score, log, best-so-far curve."""
    options = options or {"c1": 1.5, "c2": 1.5, "w": 0.7}
    np.random.seed(seed)
    log = SearchLog(score_fn)
    state = {"iteration": 0}

    def objective(particles: np.ndarray) -> np.ndarray:
        state["iteration"] += 1
        return np.array([-log.evaluate(p, state["iteration"], i) for i, p in enumerate(particles)])

    optimizer = ps.single.GlobalBestPSO(n_particles=n_particles, dimensions=len(LOWER),
                                        options=options, bounds=(LOWER, UPPER))
    best_cost, best_pos = optimizer.optimize(objective, iters=n_iterations, verbose=False)
    curve = [-c for c in optimizer.cost_history]
    return decode(best_pos), -float(best_cost), log, curve


def random_search(score_fn, n_candidates: int, seed: int = 42):
    """Same budget as PSO, candidates drawn uniformly from the same space."""
    rng = np.random.default_rng(seed)
    log = SearchLog(score_fn)
    best_so_far, best = [], (-1.0, None)
    for i in range(n_candidates):
        particle = LOWER + rng.random(len(LOWER)) * (UPPER - LOWER)
        score = log.evaluate(particle, 0, i)
        if score > best[0]:
            best = (score, decode(particle))
        best_so_far.append(best[0])
    return best[1], best[0], log, best_so_far
