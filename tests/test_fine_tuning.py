import importlib.util
import unittest

from src.fine_tuning import create_fine_tuning_dataset, prepare_for_fine_tuning
from src.model import create_ds_cnn_model


class TestFineTuning(unittest.TestCase):
    def test_prepare_for_fine_tuning_freezes_layers(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        model = create_ds_cnn_model()
        prepare_for_fine_tuning(model, freeze_layers=2, learning_rate=1e-4)
        self.assertFalse(model.layers[0].trainable)
        self.assertFalse(model.layers[1].trainable)
        self.assertTrue(any(layer.trainable for layer in model.layers[2:]))

    def test_create_fine_tuning_dataset(self) -> None:
        if (
            importlib.util.find_spec("tensorflow") is None
            or importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("soundfile") is None
            or importlib.util.find_spec("librosa") is None
        ):
            self.skipTest("tensorflow, numpy, soundfile, and librosa are required")
        import numpy as np
        import soundfile as sf
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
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

            ds = create_fine_tuning_dataset(str(failures), str(synthetic), batch_size=2)
            for features, labels in ds.take(1):
                self.assertEqual(features.shape[1:], (40, 98, 1))
                self.assertEqual(labels.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
