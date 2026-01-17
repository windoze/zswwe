from __future__ import annotations

try:  # pragma: no cover - optional dependency guard
    import tensorflow as tf
    from tensorflow.keras.utils import register_keras_serializable
except ImportError:  # pragma: no cover - optional dependency guard
    tf = None
    register_keras_serializable = None


def _f1_impl(y_true, y_pred):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred_bin)
    precision = tp / (tf.reduce_sum(y_pred_bin) + 1e-7)
    recall = tp / (tf.reduce_sum(y_true) + 1e-7)
    return 2 * precision * recall / (precision + recall + 1e-7)


if register_keras_serializable:
    f1_score = register_keras_serializable()(  # type: ignore[misc]
        _f1_impl
    )
else:
    def f1_score(y_true, y_pred):
        """Binary F1 score for keras models."""
        if tf is None:
            raise ImportError("tensorflow is required for f1_score")
        return _f1_impl(y_true, y_pred)
