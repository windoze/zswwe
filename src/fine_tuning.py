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
