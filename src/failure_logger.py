from __future__ import annotations

from datetime import datetime
from pathlib import Path


class FailureLogger:
    def __init__(self, output_dir: str | Path, sample_rate: int = 16000):
        self.output_dir = Path(output_dir)
        self.sample_rate = sample_rate
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _write(self, audio_buffer, category: str) -> Path:
        try:
            import numpy as np
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("numpy and soundfile are required for FailureLogger") from exc

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{category}_{timestamp}.wav"
        path = self.output_dir / filename
        audio = np.asarray(audio_buffer, dtype=np.float32)
        sf.write(path, audio, self.sample_rate)
        return path

    def log_false_negative(self, audio_buffer) -> Path:
        return self._write(audio_buffer, "false_negative")

    def log_false_positive(self, audio_buffer) -> Path:
        return self._write(audio_buffer, "false_positive")
