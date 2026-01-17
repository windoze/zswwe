from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from src.audio_processing import preprocess_audio


def _gather_files(data_dir: Path) -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    for class_name, label in (("wake_word", 1), ("not_wake_word", 0)):
        class_dir = data_dir / class_name
        for path in class_dir.rglob("*.wav"):
            paths.append(str(path))
            labels.append(label)
    return paths, labels


def create_dataset(
    data_dir: str | Path,
    batch_size: int = 32,
    shuffle: bool = True,
    subset: str | None = None,
    cache: bool | str = True,
    prefetch: bool = True,
) -> "tf.data.Dataset":
    """Create a tf.data.Dataset that yields (features, label)."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for create_dataset") from exc
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("numpy is required for create_dataset") from exc

    data_dir = Path(data_dir)
    if subset:
        data_dir = data_dir / subset

    paths, labels = _gather_files(data_dir)
    if not paths:
        raise ValueError(f"No audio files found in {data_dir}")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths))

    def _load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        def _py_load(path_bytes: bytes) -> np.ndarray:
            features = preprocess_audio(path_bytes.decode("utf-8"))
            if features is None:
                return np.zeros((40, 98, 1), dtype=np.float32)
            return features

        features = tf.numpy_function(_py_load, [path], tf.float32)
        features.set_shape((40, 98, 1))
        return features, tf.cast(label, tf.int32)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        if isinstance(cache, str):
            ds = ds.cache(cache)
        else:
            ds = ds.cache()
    ds = ds.batch(batch_size)
    if prefetch:
        ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
