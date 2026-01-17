from __future__ import annotations


def prepare_for_fine_tuning(model, freeze_layers: int = 5, learning_rate: float = 1e-4):
    """Freeze lower layers and recompile with a lower learning rate."""
    try:
        from tensorflow.keras import optimizers
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for fine-tuning") from exc

    for layer in model.layers[:freeze_layers]:
        layer.trainable = False
    for layer in model.layers[freeze_layers:]:
        layer.trainable = True

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_fine_tuning_dataset(
    failures_dir: str,
    synthetic_dir: str,
    batch_size: int = 16,
    synthetic_ratio: float = 0.5,
    seed: int = 42,
):
    """Build a dataset from failure samples and a subset of synthetic data."""
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow and numpy are required for fine-tuning") from exc

    from pathlib import Path
    import random
    from src.audio_processing import preprocess_audio

    random.seed(seed)
    failures_dir = Path(failures_dir)
    synthetic_dir = Path(synthetic_dir)

    failure_paths = []
    failure_labels = []
    for path in failures_dir.rglob("*.wav"):
        name = path.name.lower()
        if name.startswith("false_negative"):
            failure_paths.append(str(path))
            failure_labels.append(1)
        elif name.startswith("false_positive"):
            failure_paths.append(str(path))
            failure_labels.append(0)

    synth_wake = list((synthetic_dir / "wake_word").rglob("*.wav"))
    synth_not = list((synthetic_dir / "not_wake_word").rglob("*.wav"))
    synth_total = max(1, int(len(failure_paths) * synthetic_ratio))
    synth_wake_sample = random.sample(synth_wake, min(len(synth_wake), synth_total // 2))
    synth_not_sample = random.sample(synth_not, min(len(synth_not), synth_total - len(synth_wake_sample)))

    paths = failure_paths + [str(p) for p in synth_wake_sample + synth_not_sample]
    labels = failure_labels + [1] * len(synth_wake_sample) + [0] * len(synth_not_sample)

    if not paths:
        raise ValueError("No samples found for fine-tuning dataset.")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels)).shuffle(len(paths))

    def _load(path: tf.Tensor, label: tf.Tensor):
        def _py_load(path_bytes: bytes):
            features = preprocess_audio(path_bytes.decode("utf-8"))
            if features is None:
                return np.zeros((40, 98, 1), dtype=np.float32)
            return features

        features = tf.numpy_function(_py_load, [path], tf.float32)
        features.set_shape((40, 98, 1))
        return features, tf.cast(label, tf.int32)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
