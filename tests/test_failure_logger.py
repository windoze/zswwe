import importlib.util
import tempfile
import unittest

from src.failure_logger import FailureLogger


class TestFailureLogger(unittest.TestCase):
    def test_failure_logger_writes_files(self) -> None:
        if (
            importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("soundfile") is None
        ):
            self.skipTest("numpy and soundfile are required for this test")
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            logger = FailureLogger(tmpdir, sample_rate=16000)
            audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
            fn = logger.log_false_negative(audio)
            fp = logger.log_false_positive(audio)
            self.assertTrue(fn.exists())
            self.assertTrue(fp.exists())


if __name__ == "__main__":
    unittest.main()
