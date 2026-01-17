from __future__ import annotations

from pathlib import Path


def convert_to_tflite(
    model_path: str | Path,
    output_path: str | Path,
    quantize: bool = False,
):
    """Convert a Keras model to TFLite."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for convert_to_tflite") from exc

    model_path = Path(model_path)
    output_path = Path(output_path)
    model = tf.keras.models.load_model(model_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_model)
    return output_path
