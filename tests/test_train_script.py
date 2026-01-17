import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import train_model as train_script


class TestTrainScript(unittest.TestCase):
    def test_train_script_runs_minimal(self) -> None:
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
            base = Path(tmpdir)
            for split in ("train", "val", "test"):
                for cls in ("wake_word", "not_wake_word"):
                    (base / split / cls).mkdir(parents=True, exist_ok=True)
                    audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
                    sf.write(base / split / cls / f"{split}_{cls}.wav", audio, 16000)

            args = [
                "train_model.py",
                "--data-dir",
                str(base),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--output-dir",
                str(base / "models"),
            ]
            with mock.patch("sys.argv", args):
                self.assertEqual(train_script.main(), 0)


if __name__ == "__main__":
    unittest.main()
