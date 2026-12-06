# data/splits.py
"""Leakage-safe splitting.

Genes are first clustered by sequence similarity (shared k-mers), so duplicate
records and close paralogues end up in the same group. All splits are then made
over these groups, never over individual windows.
"""
import logging
from collections import defaultdict
from typing import Dict, List

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)

_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _canonical_kmers(seq: str, k: int) -> set:
    rc = seq.translate(_COMPLEMENT)[::-1]
    n = len(seq)
    out = set()
    for i in range(n - k + 1):
        fwd = seq[i:i + k]
        if "N" in fwd:
            continue
        rev = rc[n - i - k:n - i]
        out.add(min(fwd, rev))
    return out


def _shared_fraction(kmer_sets: List[set]) -> Dict[tuple, float]:
    """Containment |A & B| / min(|A|, |B|) for every pair that shares a k-mer."""
    index = defaultdict(list)
    for gi, kmers in enumerate(kmer_sets):
        for km in kmers:
            index[km].append(gi)
    shared = defaultdict(int)
    for owners in index.values():
        if 1 < len(owners) <= 50:          # ignore k-mers present in many genes (repeats)
            for a in range(len(owners)):
                for b in range(a + 1, len(owners)):
                    shared[(owners[a], owners[b])] += 1
    return {pair: count / max(1, min(len(kmer_sets[pair[0]]), len(kmer_sets[pair[1]])))
            for pair, count in shared.items()}


def similarity_groups(genes, k: int = 20, cds_threshold: float = 0.3,
                      genomic_threshold: float = 0.5):
    """Union genes whose coding sequences share >= cds_threshold of their k-mers,
    or whose full sequences share >= genomic_threshold.

    Returns an array with the group id of every gene and a list of the merged pairs.
    """
    cds_sets, genomic_sets = [], []
    for g in genes:
        cds_seq = "".join(g.sequence[s:e] for s, e in g.cds_segments)
        cds_sets.append(_canonical_kmers(cds_seq, k))
        genomic_sets.append(_canonical_kmers(g.sequence, k))

    parent = list(range(len(genes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    merged = []
    for sets, threshold, kind in ((cds_sets, cds_threshold, "cds"),
                                  (genomic_sets, genomic_threshold, "genomic")):
        for (a, b), frac in _shared_fraction(sets).items():
            if frac >= threshold:
                merged.append({"a": genes[a].accession, "b": genes[b].accession,
                               "kind": kind, "shared_fraction": round(frac, 3)})
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    roots = [find(i) for i in range(len(genes))]
    remap = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    groups = np.array([remap[r] for r in roots])
    logger.info(f"{len(genes)} genes -> {groups.max() + 1} similarity groups ({len(merged)} similar pairs)")
    return groups, merged


def holdout_test_groups(y: np.ndarray, window_groups: np.ndarray, n_splits: int = 7,
                        random_state: int = 42):
    """Hold out one fold of gene groups (about 1/n_splits of the genes) as the test set."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dev_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, window_groups))
    return dev_idx, test_idx


def group_kfold(y: np.ndarray, window_groups: np.ndarray, n_splits: int = 5,
                random_state: int = 42):
    """Gene-grouped, class-stratified k-fold over the given windows."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(sgkf.split(np.zeros(len(y)), y, window_groups))
