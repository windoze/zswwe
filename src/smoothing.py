from __future__ import annotations


class DetectionSmoother:
    """Debounce wake word detection using consecutive thresholds and cooldown."""

    def __init__(self, threshold: float = 0.8, consecutive_required: int = 2, cooldown_windows: int = 2):
        if consecutive_required <= 0:
            raise ValueError("consecutive_required must be positive")
        if cooldown_windows < 0:
            raise ValueError("cooldown_windows must be non-negative")
        self.threshold = threshold
        self.consecutive_required = consecutive_required
        self.cooldown_windows = cooldown_windows
        self._count = 0
        self._cooldown = 0

    def update(self, score: float) -> bool:
        if self._cooldown > 0:
            self._cooldown -= 1
            return False

        if score >= self.threshold:
            self._count += 1
        else:
            self._count = 0

        if self._count >= self.consecutive_required:
            self._count = 0
            self._cooldown = self.cooldown_windows
            return True
        return False
