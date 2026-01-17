import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import fine_tune_model
from src.model import create_ds_cnn_model


class TestFineTuneScript(unittest.TestCase):
    def test_fine_tune_script_runs(self) -> None:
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
            model = create_ds_cnn_model()
            model_path = base / "model.keras"
            model.save(model_path)

            failures = base / "failures"
            failures.mkdir()
            audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
            sf.write(failures / "false_negative_1.wav", audio, 16000)
            sf.write(failures / "false_positive_1.wav", audio, 16000)

            synthetic = base / "synthetic"
            (synthetic / "wake_word").mkdir(parents=True, exist_ok=True)
            (synthetic / "not_wake_word").mkdir(parents=True, exist_ok=True)
            sf.write(synthetic / "wake_word" / "a.wav", audio, 16000)
            sf.write(synthetic / "not_wake_word" / "b.wav", audio, 16000)

            args = [
                "fine_tune_model.py",
                "--model-path",
                str(model_path),
                "--failures-dir",
                str(failures),
                "--synthetic-dir",
                str(synthetic),
                "--output-dir",
                str(base / "out"),
                "--epochs",
                "1",
                "--freeze-layers",
                "1",
            ]
            with mock.patch("sys.argv", args):
                self.assertEqual(fine_tune_model.main(), 0)
            self.assertTrue((base / "out" / "fine_tuned.keras").exists())


if __name__ == "__main__":
    unittest.main()
