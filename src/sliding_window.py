from __future__ import annotations

from typing import Callable

from src.audio_processing import extract_mfcc, fix_length


class SlidingWindowProcessor:
    """Run inference on a sliding window and apply smoothing."""

    def __init__(
        self,
        detector,
        buffer,
        smoother,
        sample_rate: int = 16000,
        window_interval_ms: int = 100,
        callback: Callable[[float], None] | None = None,
    ):
        self.detector = detector
        self.buffer = buffer
        self.smoother = smoother
        self.sample_rate = sample_rate
        self.window_interval_ms = window_interval_ms
        self.callback = callback

    def process(self) -> tuple[float, bool]:
        audio = self.buffer.get()
        audio = fix_length(audio, self.sample_rate)
        features = extract_mfcc(audio, sr=self.sample_rate)
        score = self.detector.predict(features)
        triggered = self.smoother.update(score)
        if triggered and self.callback:
            self.callback(score)
        return score, triggered
