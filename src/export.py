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
    from src.metrics import f1_score

    model = tf.keras.models.load_model(model_path, custom_objects={"f1_score": f1_score})

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_model)
    return output_path


def validate_tflite(
    tflite_path: str | Path,
    keras_model,
    test_data,
) -> dict[str, float]:
    """Compare TFLite outputs to the original Keras model."""
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow and numpy are required for validate_tflite") from exc

    tflite_path = Path(tflite_path)
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    diffs = []
    for sample in test_data:
        if isinstance(sample, tuple):
            features = sample[0]
        else:
            features = sample
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 3:
            features = np.expand_dims(features, axis=0)

        keras_pred = keras_model.predict(features, verbose=0)
        interpreter.set_tensor(input_details["index"], features)
        interpreter.invoke()
        tflite_pred = interpreter.get_tensor(output_details["index"])
        diffs.append(np.abs(keras_pred - tflite_pred).mean())

    if not diffs:
        raise ValueError("No samples provided for validation.")

    return {
        "mean_abs_diff": float(np.mean(diffs)),
        "max_abs_diff": float(np.max(diffs)),
    }
