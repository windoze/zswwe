from __future__ import annotations

from collections import deque


class AudioInputStream:
    """Capture microphone audio using PyAudio with a callback queue."""

    def __init__(self, sample_rate: int = 16000, chunk_size: int = 1600, pyaudio_instance=None):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self._pyaudio = pyaudio_instance
        self._stream = None
        self._queue: deque[bytes] = deque()

    def _ensure_pyaudio(self):
        if self._pyaudio is None:
            try:
                import pyaudio
            except ImportError as exc:  # pragma: no cover - optional dependency guard
                raise ImportError("pyaudio is required for audio capture") from exc
            self._pyaudio = pyaudio.PyAudio()

    def _callback(self, in_data, frame_count, time_info, status):
        self._queue.append(in_data)
        return (None, 0)

    def start(self) -> None:
        self._ensure_pyaudio()
        import pyaudio

        if self._stream is not None:
            return
        self._stream = self._pyaudio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._callback,
        )
        self._stream.start_stream()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop_stream()
        self._stream.close()
        self._stream = None

    def _enqueue(self, data: bytes) -> None:
        self._queue.append(data)

    def read(self):
        if not self._queue:
            return None
        data = self._queue.popleft()
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("numpy is required for audio decoding") from exc
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        if audio.size:
            audio /= 32768.0
        return audio
