import importlib.util
import unittest
from unittest import mock

from src.ring_buffer import RingBuffer
from src.sliding_window import SlidingWindowProcessor
from src.smoothing import DetectionSmoother


class FakeDetector:
    def __init__(self, score: float):
        self.score = score

    def predict(self, features):
        return self.score


class TestSlidingWindow(unittest.TestCase):
    def test_process_triggers(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is required for this test")
        import numpy as np

        buffer = RingBuffer(16000)
        buffer.push(np.zeros(16000, dtype=np.float32))
        smoother = DetectionSmoother(threshold=0.8, consecutive_required=2, cooldown_windows=0)
        detector = FakeDetector(0.9)
        processor = SlidingWindowProcessor(detector, buffer, smoother)

        with mock.patch("src.sliding_window.extract_mfcc", return_value=np.zeros((40, 98, 1))):
            score1, trig1 = processor.process()
            score2, trig2 = processor.process()

        self.assertFalse(trig1)
        self.assertTrue(trig2)
        self.assertEqual(score1, 0.9)
        self.assertEqual(score2, 0.9)


if __name__ == "__main__":
    unittest.main()
