# model/cnn.py
"""1D-CNN for exon (coding) window classification."""
from typing import Any, Dict, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers

# Architecture used before any search (the "baseline CNN" in the ablation).
DEFAULT_PARAMS = {
    "n_conv_layers": 2,
    "filters": [32, 64],
    "kernel_sizes": [3, 5],
    "pool_sizes": [2, 2],
    "dense_units": [128],
    "dropout_rate": 0.3,
    "learning_rate": 0.001,
}

# Architecture reported in the original submission (Table 2), found by the earlier,
# leaky PSO run. Used to show how the evaluation protocol alone changes the results.
SUBMITTED_PARAMS = {
    "n_conv_layers": 2,
    "filters": [104, 54],
    "kernel_sizes": [7, 7],
    "pool_sizes": [3, 3],
    "dense_units": [109],
    "dropout_rate": 0.4739039510987195,
    "learning_rate": 0.0014651437389923388,
}


def focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, tf.shape(y_pred)), y_pred.dtype)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        return tf.reduce_mean(-alpha_t * tf.pow(1 - p_t, gamma) * tf.math.log(p_t))
    return loss


class ExonCNN:
    def __init__(self, input_shape: Tuple[int, int], l2: float = 1e-4):
        """
        Args:
            input_shape: (window length, one-hot channels)
            l2: L2 weight penalty on conv and dense kernels (0 disables it)
        """
        self.input_shape = input_shape
        self.l2 = l2

    def build_model(self, params: Dict[str, Any], loss: str = "binary_crossentropy") -> tf.keras.Model:
        n_conv_layers = int(params.get("n_conv_layers", 2))
        filters = list(params.get("filters", [32, 64]))[:n_conv_layers]
        kernel_sizes = list(params.get("kernel_sizes", [3, 5]))[:n_conv_layers]
        pool_sizes = list(params.get("pool_sizes", [2, 2]))[:n_conv_layers]
        dense_units = list(params.get("dense_units", [128]))
        dropout_rate = float(params.get("dropout_rate", 0.3))
        learning_rate = float(params.get("learning_rate", 0.001))
        reg = regularizers.l2(self.l2) if self.l2 else None

        model = models.Sequential([layers.Input(shape=self.input_shape)])
        length = self.input_shape[0]
        for i in range(n_conv_layers):
            model.add(layers.Conv1D(filters[i], kernel_sizes[i], activation="relu",
                                    padding="same", kernel_regularizer=reg))
            # Skip pooling once the sequence is too short to pool further.
            if length // pool_sizes[i] >= 1:
                model.add(layers.MaxPooling1D(pool_size=pool_sizes[i]))
                length //= pool_sizes[i]
        model.add(layers.Flatten())
        for units in dense_units:
            model.add(layers.Dense(int(units), activation="relu", kernel_regularizer=reg))
            model.add(layers.Dropout(dropout_rate))
        model.add(layers.Dense(1, activation="sigmoid"))

        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss=focal_loss() if loss == "focal_loss" else "binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="auc"),
                     tf.keras.metrics.AUC(curve="PR", name="auprc")],
        )
        return model
