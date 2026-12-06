# experiments/e6_analyses.py
"""Post-hoc analyses of the final model on the held-out test genes.

- recall by length of the coding exon segment containing the window centre (micro-exons < 50 bp)
- specificity by distance of non-coding window centres to the nearest coding boundary
- per-gene AUPRC distribution
- first-layer filter motifs and their enrichment at annotated coding-exon boundaries
- inference throughput on this machine's CPU
"""
import os
import platform
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score

from common import RESULTS, build_dataset, load_config, save_json, setup

log = setup("e6_analyses")
cfg = load_config()
ds = build_dataset(cfg)
X, y, genes = ds["X"], ds["y"], ds["genes"]
test = np.load(os.path.join(RESULTS, "final", "test_indices.npy"))
probs = np.load(os.path.join(RESULTS, "final", "test_probs_per_seed.npy"))
assert np.array_equal(test, ds["test_idx"])
p = probs.mean(0)
pred = (p >= 0.5).astype(int)
out = {}

# Exon-length and boundary-distance analyses.
seg_len, dist = np.full(len(test), -1), np.full(len(test), -1)
for k, w in enumerate(test):
    g, c = genes[ds["gene_idx"][w]], ds["centres"][w]
    if y[w] == 1:
        for s, e in g.cds_segments:
            if s <= c < e:
                seg_len[k] = e - s
                break
    else:
        bounds = np.array([b for se in g.cds_segments for b in se])
        dist[k] = int(np.min(np.abs(bounds - c)))

length_bins = [(0, 50, "<50 bp (micro-exon)"), (50, 100, "50-99 bp"), (100, 200, "100-199 bp"),
               (200, 10 ** 9, ">=200 bp")]
out["recall_by_coding_segment_length"] = []
for lo, hi, name in length_bins:
    m = (seg_len >= lo) & (seg_len < hi)
    out["recall_by_coding_segment_length"].append(
        {"bin": name, "positive_windows": int(m.sum()),
         "recall": float(pred[m].mean()) if m.any() else None})
dist_bins = [(0, 25, "0-24 bp"), (25, 100, "25-99 bp"), (100, 500, "100-499 bp"), (500, 10 ** 9, ">=500 bp")]
out["specificity_by_distance_to_coding_boundary"] = []
for lo, hi, name in dist_bins:
    m = (dist >= lo) & (dist < hi)
    out["specificity_by_distance_to_coding_boundary"].append(
        {"bin": name, "negative_windows": int(m.sum()),
         "specificity": float(1 - pred[m].mean()) if m.any() else None})

# Per-gene AUPRC.
per_gene = []
for gi in ds["test_genes"]:
    m = ds["gene_idx"][test] == gi
    if y[test][m].sum() >= 3 and (1 - y[test][m]).sum() >= 3:
        per_gene.append({"accession": genes[gi].accession, "windows": int(m.sum()),
                         "positives": int(y[test][m].sum()),
                         "auprc": float(average_precision_score(y[test][m], p[m]))})
vals = np.array([r["auprc"] for r in per_gene])
out["per_gene_auprc"] = {"genes_evaluated": len(per_gene), "median": float(np.median(vals)),
                         "q1": float(np.percentile(vals, 25)), "q3": float(np.percentile(vals, 75)),
                         "min": float(vals.min()), "max": float(vals.max()), "genes": per_gene}

# First-layer filter motifs.
model = tf.keras.models.load_model(os.path.join(RESULTS, "final", "final_model_seed1.keras"), compile=False)
conv = next(l for l in model.layers if isinstance(l, tf.keras.layers.Conv1D))
act_model = tf.keras.Model(model.inputs, conv.output)
Xt = X[test]
acts = act_model.predict(Xt, batch_size=512, verbose=0)          # (n, L, filters)
k = conv.kernel_size[0]
pad = (k - 1) // 2
bases = np.array(list("ACGT"))
# Boundary positions within each test window: coding-segment starts (acceptor side) and ends (donor side).
starts_w = np.array(ds["centres"])[test] - ds["window_size"] // 2
boundary = np.zeros(acts.shape[:2], dtype=bool)
for n, w in enumerate(test):
    g = genes[ds["gene_idx"][w]]
    for s, e in g.cds_segments:
        for b in (s, e):
            pos = b - starts_w[n]
            if 0 <= pos < acts.shape[1]:
                boundary[n, max(0, pos - 3):pos + 4] = True
filters = []
for f in range(acts.shape[2]):
    a = acts[:, :, f]
    thr = 0.5 * a.max()
    if thr <= 0:
        continue
    hits = np.argwhere(a > thr)
    if len(hits) < 20:
        continue
    pwm = np.zeros((k, 4))
    for n, pos in hits[:5000]:
        lo = pos - pad
        for j in range(k):
            if 0 <= lo + j < Xt.shape[1]:
                pwm[j] += Xt[n, lo + j]
    pwm = pwm / np.maximum(1, pwm.sum(1, keepdims=True))
    ic = float(np.sum(2 + np.sum(np.where(pwm > 0, pwm * np.log2(pwm), 0), axis=1)))
    consensus = "".join(bases[r.argmax()] if r.max() >= 0.5 else "n" for r in pwm)
    enrichment = float(boundary[a > thr].mean() / boundary.mean())
    filters.append({"filter": f, "hits": int(len(hits)), "information_content_bits": round(ic, 2),
                    "consensus": consensus, "boundary_enrichment": round(enrichment, 2),
                    "contains_GT_or_AG": ("GT" in consensus) or ("AG" in consensus)})
filters.sort(key=lambda r: -r["information_content_bits"])
out["first_layer_filters"] = {"kernel_size": k, "n_filters": int(acts.shape[2]),
                              "boundary_fraction_of_positions": float(boundary.mean()),
                              "top_by_information": filters[:15],
                              "n_filters_enriched_2x_at_boundaries": int(sum(r["boundary_enrichment"] >= 2 for r in filters))}

# Inference throughput (CPU).
batch = X[:20000]
model.predict(batch[:2048], batch_size=1024, verbose=0)
t = time.time()
model.predict(batch, batch_size=1024, verbose=0)
per_sec = len(batch) / (time.time() - t)
out["inference"] = {"device": f"CPU ({platform.machine()}, {os.cpu_count()} cores)",
                    "windows_per_second": round(per_sec), "step_bp": cfg["data"]["step_size"],
                    "estimated_seconds_per_100Mb": round(1e8 / cfg["data"]["step_size"] / per_sec, 1),
                    "params": int(model.count_params())}
save_json(out, "analyses", "analyses.json")
log.info({k: v for k, v in out.items() if k not in ("per_gene_auprc", "first_layer_filters")})
