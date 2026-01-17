import unittest

from src.smoothing import DetectionSmoother


class TestSmoothing(unittest.TestCase):
    def test_debouncing(self) -> None:
        smoother = DetectionSmoother(threshold=0.8, consecutive_required=2, cooldown_windows=1)
        self.assertFalse(smoother.update(0.9))
        self.assertTrue(smoother.update(0.9))
        self.assertFalse(smoother.update(0.95))
        self.assertFalse(smoother.update(0.7))
        self.assertFalse(smoother.update(0.9))
        self.assertTrue(smoother.update(0.9))

    def test_single_spike_no_trigger(self) -> None:
        smoother = DetectionSmoother(threshold=0.8, consecutive_required=2, cooldown_windows=0)
        self.assertFalse(smoother.update(0.9))
        self.assertFalse(smoother.update(0.2))


if __name__ == "__main__":
    unittest.main()
