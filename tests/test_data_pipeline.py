import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.data_pipeline import create_dataset


class TestDataPipeline(unittest.TestCase):
    def test_create_dataset_shapes_and_labels(self) -> None:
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
            sf.write(base / "wake_word" / "sample1.wav", audio, 16000)
            sf.write(base / "not_wake_word" / "sample2.wav", audio, 16000)

            ds = create_dataset(Path(tmpdir), batch_size=2, shuffle=False, subset="train")
            for features, labels in ds.take(1):
                self.assertEqual(features.shape[1:], (40, 98, 1))
                self.assertEqual(labels.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
