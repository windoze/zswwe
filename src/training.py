from __future__ import annotations

from pathlib import Path

from src.config import ModelConfig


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
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for train_model") from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    learning_rate = config.learning_rate if config else 1e-3
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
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
    return history
