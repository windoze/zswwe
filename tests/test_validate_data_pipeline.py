import importlib.util
import tempfile
import unittest
from pathlib import Path

from scripts.validate_data_pipeline import validate_data_pipeline


class TestValidateDataPipeline(unittest.TestCase):
    def test_validate_data_pipeline_stats(self) -> None:
        if (
            importlib.util.find_spec("tensorflow") is None
            or importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("soundfile") is None
            or importlib.util.find_spec("librosa") is None
        ):
            self.skipTest("tensorflow, numpy, soundfile, and librosa are required")
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "train"
            (base / "wake_word").mkdir(parents=True, exist_ok=True)
            (base / "not_wake_word").mkdir(parents=True, exist_ok=True)
            audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
            sf.write(base / "wake_word" / "a.wav", audio, 16000)
            sf.write(base / "not_wake_word" / "b.wav", audio, 16000)

            stats = validate_data_pipeline(Path(tmpdir), batch_size=2, subset="train")
            self.assertEqual(int(stats["total"]), 2)
            self.assertEqual(int(stats["wake_word"]), 1)
            self.assertEqual(int(stats["not_wake_word"]), 1)


if __name__ == "__main__":
    unittest.main()
