# training/trainer.py
"""Model fitting and evaluation shared by every experiment.

fit_model() always receives an already-split training set and a validation set
made of different genes. Imbalance handling is applied to the training set only.
"""
import logging
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

from data.preprocessor import resample

logger = logging.getLogger(__name__)

# Same seed -> same model on GPU as well as CPU (GPU kernels otherwise sum in varying order),
# so a configuration trained by two different scripts reports identical numbers.
tf.config.experimental.enable_op_determinism()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n": int(len(y_true)),
        "n_positive": int(np.sum(y_true)),
    }


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold maximising F1 - only ever chosen on validation data."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


class HeldOutMonitor(tf.keras.callbacks.Callback):
    """Records loss and AUPRC on a held-out set after every epoch (reporting only, never selection)."""

    def __init__(self, X, y):
        super().__init__()
        self.X, self.y, self.loss, self.auprc = X, y, [], []

    def on_epoch_end(self, epoch, logs=None):
        p = np.clip(self.model.predict(self.X, batch_size=1024, verbose=0).ravel(), 1e-7, 1 - 1e-7)
        self.loss.append(float(-np.mean(self.y * np.log(p) + (1 - self.y) * np.log(1 - p))))
        self.auprc.append(float(average_precision_score(self.y, p)))


def fit_model(build_model, params: Dict[str, Any],
              X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              imbalance: str = "smote", seed: int = 42,
              max_epochs: int = 50, patience: Optional[int] = 5,
              batch_size: int = 128, verbose: int = 0, extra_callbacks=None):
    """Train one model. Returns (model, history dict, number of training samples after resampling).

    patience=None reproduces the original submission (fixed epochs, no early stopping).
    """
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    X_fit, y_fit = resample(X_train, y_train, imbalance, random_state=seed)
    class_weight = None
    if imbalance == "class_weight":
        pos = y_train.mean()
        class_weight = {0: 0.5 / (1 - pos), 1: 0.5 / pos}

    model = build_model(params, loss="focal_loss" if imbalance == "focal_loss" else "binary_crossentropy")
    callbacks = list(extra_callbacks or [])
    if patience is not None:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_auprc", mode="max", patience=patience, restore_best_weights=True))
    history = model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=max_epochs,
                        batch_size=batch_size, class_weight=class_weight, shuffle=True,
                        callbacks=callbacks, verbose=verbose)
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    hist["best_epoch"] = (int(np.argmax(hist["val_auprc"])) + 1) if patience is not None else len(hist["loss"])
    return model, hist, int(len(y_fit))


def predict(model, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    return model.predict(X, batch_size=batch_size, verbose=0).ravel()
