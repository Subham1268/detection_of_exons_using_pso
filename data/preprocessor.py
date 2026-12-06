# data/preprocessor.py
"""One-hot encoding and class-imbalance handling.

Resampling is only ever applied to the training portion of a split, after the
split has been made. Validation and test windows are never resampled.
"""
import logging
from typing import List, Tuple

import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler

logger = logging.getLogger(__name__)

_LOOKUP = np.full(256, -1, dtype=np.int64)
for _i, _base in enumerate("ACGT"):
    _LOOKUP[ord(_base)] = _i


def encode_sequences(sequences: List[str], n_channels: int = 4) -> np.ndarray:
    """One-hot encode DNA windows.

    n_channels=4: A, C, G, T; ambiguous bases (N, etc.) are all-zero vectors (revision).
    n_channels=5: A, C, G, T, N/other (original submission).
    """
    codes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    idx = _LOOKUP[codes].reshape(len(sequences), -1)
    encoded = np.zeros(idx.shape + (n_channels,), dtype=np.float32)
    known = idx >= 0
    rows, cols = np.nonzero(known)
    encoded[rows, cols, idx[known]] = 1.0
    if n_channels == 5:
        rows, cols = np.nonzero(~known)
        encoded[rows, cols, 4] = 1.0
    return encoded


RESAMPLERS = {
    "none": None,
    "random_oversampling": RandomOverSampler,
    "smote": SMOTE,
    "borderline_smote": BorderlineSMOTE,
    "adasyn": ADASYN,
}


def resample(X: np.ndarray, y: np.ndarray, method: str, random_state: int = 42,
             k_neighbors: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Rebalance a training set. Never call this on validation or test data."""
    if method in ("none", "class_weight", "focal_loss") or len(np.unique(y)) < 2:
        return X, y
    cls = RESAMPLERS[method]
    kwargs = {"random_state": random_state}
    if method in ("smote", "borderline_smote"):
        kwargs["k_neighbors"] = k_neighbors
    elif method == "adasyn":
        kwargs["n_neighbors"] = k_neighbors
    shape = X.shape
    X_res, y_res = cls(**kwargs).fit_resample(X.reshape(shape[0], -1), y)
    return X_res.reshape((-1,) + shape[1:]).astype(np.float32), y_res
