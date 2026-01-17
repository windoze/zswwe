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
