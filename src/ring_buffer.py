from __future__ import annotations

import threading


class RingBuffer:
    """Fixed-size ring buffer for audio samples."""

    def __init__(self, capacity_samples: int):
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("numpy is required for RingBuffer") from exc

        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self.capacity = int(capacity_samples)
        self._buffer = np.zeros(self.capacity, dtype=np.float32)
        self._lock = threading.Lock()

    def push(self, audio_chunk) -> None:
        import numpy as np

        chunk = np.asarray(audio_chunk, dtype=np.float32).flatten()
        if chunk.size == 0:
            return
        with self._lock:
            if chunk.size >= self.capacity:
                self._buffer[:] = chunk[-self.capacity :]
                return
            self._buffer[:- chunk.size] = self._buffer[chunk.size :]
            self._buffer[-chunk.size :] = chunk

    def get(self):
        with self._lock:
            return self._buffer.copy()
