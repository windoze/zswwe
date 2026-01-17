from __future__ import annotations


def depthwise_separable_block(x, filters: int, kernel_size: int | tuple[int, int] = 3):
    """Depthwise separable convolution block for DS-CNN."""
    try:
        from tensorflow.keras import layers
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for depthwise_separable_block") from exc

    x = layers.DepthwiseConv2D(kernel_size, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, (1, 1), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def create_ds_cnn_model(
    input_shape: tuple[int, int, int] = (40, 98, 1),
    num_classes: int = 1,
    base_filters: int = 16,
    num_blocks: int = 4,
    dropout_rate: float = 0.2,
):
    """Create a compact DS-CNN model for wake word detection."""
    try:
        from tensorflow.keras import layers, models
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("tensorflow is required for create_ds_cnn_model") from exc

    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(base_filters, (3, 3), padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    for _ in range(num_blocks):
        x = depthwise_separable_block(x, filters=base_filters)

    x = layers.GlobalAveragePooling2D()(x)
    if dropout_rate:
        x = layers.Dropout(dropout_rate)(x)

    activation = "sigmoid" if num_classes == 1 else "softmax"
    outputs = layers.Dense(num_classes, activation=activation)(x)
    return models.Model(inputs, outputs)
