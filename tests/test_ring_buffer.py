import importlib.util
import unittest

from src.ring_buffer import RingBuffer


class TestRingBuffer(unittest.TestCase):
    def test_ring_buffer_shift(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is required for this test")
        import numpy as np

        buf = RingBuffer(6)
        buf.push(np.array([1, 2, 3], dtype=np.float32))
        np.testing.assert_array_equal(buf.get(), np.array([0, 0, 0, 1, 2, 3], dtype=np.float32))

        buf.push(np.array([4, 5], dtype=np.float32))
        np.testing.assert_array_equal(buf.get(), np.array([0, 1, 2, 3, 4, 5], dtype=np.float32))

    def test_ring_buffer_overwrite(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is required for this test")
        import numpy as np

        buf = RingBuffer(4)
        buf.push(np.array([1, 2, 3, 4, 5], dtype=np.float32))
        np.testing.assert_array_equal(buf.get(), np.array([2, 3, 4, 5], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
