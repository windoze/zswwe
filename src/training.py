from __future__ import annotations

from pathlib import Path
import json

from src.config import ModelConfig
from src.audio_processing import preprocess_audio


def train_model(
    model,
    train_ds,
    val_ds,
    config: ModelConfig | None = None,
    epochs: int = 30,
    output_dir: str | Path = "models",
    run_name: str = "ds_cnn",
):
    """Compile and train the model with standard callbacks."""
    try:
        from tensorflow.keras import callbacks, optimizers
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for train_model") from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    learning_rate = config.learning_rate if config else 1e-3
    def f1_score(y_true, y_pred):
        y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        tp = tf.reduce_sum(y_true * y_pred_bin)
        precision = tp / (tf.reduce_sum(y_pred_bin) + 1e-7)
        recall = tp / (tf.reduce_sum(y_true) + 1e-7)
        return 2 * precision * recall / (precision + recall + 1e-7)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            f1_score,
        ],
    )

    cb = [
        callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        callbacks.ModelCheckpoint(
            filepath=output_dir / f"{run_name}.keras",
            monitor="val_loss",
            save_best_only=True,
        ),
        callbacks.TensorBoard(log_dir=output_dir / "logs" / run_name),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=cb,
    )

    history_path = output_dir / f"{run_name}_history.json"
    history_path.write_text(json.dumps(history.history, indent=2))
    return history


def evaluate_hard_negatives(
    model,
    hard_negative_dir: str | Path,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Evaluate false positive rate on hard negatives."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("numpy is required for evaluate_hard_negatives") from exc

    hard_negative_dir = Path(hard_negative_dir)
    files = list(hard_negative_dir.rglob("*.wav"))
    if not files:
        raise ValueError(f"No hard negative samples found in {hard_negative_dir}")

    predictions = []
    for path in files:
        features = preprocess_audio(str(path))
        if features is None:
            continue
        features = np.expand_dims(features, axis=0)
        score = float(model.predict(features, verbose=0)[0][0])
        predictions.append({"path": str(path), "score": score})

    total = len(predictions)
    if total == 0:
        raise ValueError("No valid samples for hard negative evaluation.")

    false_positives = sum(1 for item in predictions if item["score"] >= threshold)
    fpr = false_positives / total
    return {
        "total": total,
        "false_positives": false_positives,
        "fpr": fpr,
        "predictions": predictions,
    }
