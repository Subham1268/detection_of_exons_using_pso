# data/extractor.py
"""Gene loading and sliding-window extraction.

Every window keeps the index of the gene it came from, so that all later
splits (test hold-out, cross-validation folds, PSO validation) can keep every
window of a gene - and of any similar gene - on the same side of the split.
"""
import glob
import logging
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from Bio import SeqIO

logger = logging.getLogger(__name__)


@dataclass
class Gene:
    accession: str
    sequence: str
    coding_mask: np.ndarray            # 1 where the nucleotide lies in an annotated CDS segment
    cds_segments: List[Tuple[int, int]] = field(default_factory=list)  # coding exon segments (0-based, end-exclusive)


def load_genes(raw_dir: str, organism: str = "Homo sapiens",
               feature_types: Tuple[str, ...] = ("CDS",)) -> Tuple[List[Gene], List[Tuple[str, str]]]:
    """Load one gene per GenBank file and build its nucleotide-level coding mask.

    Records from another organism, or without any CDS annotation, are skipped and
    reported so the exclusion is documented.
    """
    genes, skipped = [], []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.gb"))):
        record = SeqIO.read(path, "genbank")
        accession = os.path.basename(path).split(".")[0]
        record_organism = record.annotations.get("organism")
        mask = np.zeros(len(record.seq), dtype=np.int8)
        segments = set()
        for feature in record.features:
            if feature.type not in feature_types:
                continue
            for part in feature.location.parts:
                start, end = int(part.start), int(part.end)
                if start < end:
                    mask[start:end] = 1
                    segments.add((start, end))
        if organism is not None and record_organism != organism:
            skipped.append((accession, f"organism is '{record_organism}'"))
            continue
        if not segments:
            skipped.append((accession, f"no {'/'.join(feature_types)} annotation"))
            continue
        genes.append(Gene(accession, str(record.seq).upper(), mask, sorted(segments)))
    logger.info(f"Loaded {len(genes)} genes from {raw_dir}; skipped {len(skipped)}: {skipped}")
    return genes, skipped


def make_windows(genes: List[Gene], window_size: int, step_size: int,
                 label_mode: str = "center"):
    """Slide a window along every gene.

    label_mode:
        "center"   - label 1 if the window's centre nucleotide is coding (used in the revision)
        "majority" - label 1 if at least 50% of the window is coding (original submission)

    Returns sequences, labels, gene index of each window, and the window centre position.
    """
    sequences, labels, gene_idx, centres = [], [], [], []
    half = window_size // 2
    for gi, gene in enumerate(genes):
        for start in range(0, len(gene.sequence) - window_size + 1, step_size):
            if label_mode == "center":
                label = int(gene.coding_mask[start + half])
            elif label_mode == "majority":
                label = int(gene.coding_mask[start:start + window_size].mean() >= 0.5)
            else:
                raise ValueError(f"Unknown label_mode: {label_mode}")
            sequences.append(gene.sequence[start:start + window_size])
            labels.append(label)
            gene_idx.append(gi)
            centres.append(start + half)
    return sequences, np.array(labels, dtype=np.int64), np.array(gene_idx), np.array(centres)
