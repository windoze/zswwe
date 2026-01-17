from __future__ import annotations

from pathlib import Path
import time


class WakeWordDetector:
    def __init__(self, model_path: str | Path):
        try:
            import tensorflow as tf
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("tensorflow is required for WakeWordDetector") from exc

        self._interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()[0]
        self._output_details = self._interpreter.get_output_details()[0]

    def predict(self, mfcc_features) -> float:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("numpy is required for predict") from exc

        features = np.asarray(mfcc_features)
        if features.ndim == 3:
            features = np.expand_dims(features, axis=0)
        dtype = self._input_details["dtype"]
        features = features.astype(dtype)
        self._interpreter.set_tensor(self._input_details["index"], features)
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(self._output_details["index"])
        return float(output[0][0])


def benchmark_inference(detector: WakeWordDetector, mfcc_features, num_runs: int = 50) -> dict[str, float]:
    """Benchmark inference latency for a fixed input."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("numpy is required for benchmarking") from exc

    features = np.asarray(mfcc_features)
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        detector.predict(features)
        times.append(time.perf_counter() - start)
    return {
        "mean_ms": float(np.mean(times) * 1000.0),
        "std_ms": float(np.std(times) * 1000.0),
        "max_ms": float(np.max(times) * 1000.0),
    }
