import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.config import ModelConfig
from src.model import create_ds_cnn_model
from src.training import evaluate_hard_negatives, train_model


class TestTraining(unittest.TestCase):
    def test_train_model_runs(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import numpy as np
        import tensorflow as tf

        features = np.random.normal(size=(4, 40, 98, 1)).astype(np.float32)
        labels = np.array([0, 1, 0, 1], dtype=np.float32)
        train_ds = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)
        val_ds = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)

        model = create_ds_cnn_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            history = train_model(
                model,
                train_ds,
                val_ds,
                config=ModelConfig(),
                epochs=1,
                output_dir=Path(tmpdir),
                run_name="test_run",
            )
            self.assertTrue(history.history)
            self.assertTrue((Path(tmpdir) / "test_run.keras").exists())
            history_path = Path(tmpdir) / "test_run_history.json"
            self.assertTrue(history_path.exists())
            self.assertIn("precision", history.history)

    def test_evaluate_hard_negatives(self) -> None:
        if (
            importlib.util.find_spec("tensorflow") is None
            or importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("soundfile") is None
            or importlib.util.find_spec("librosa") is None
        ):
            self.skipTest("tensorflow, numpy, soundfile, and librosa are required")
        import numpy as np
        import soundfile as sf
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
            sf.write(base / "a.wav", audio, 16000)
            sf.write(base / "b.wav", audio, 16000)

            inputs = tf.keras.Input(shape=(40, 98, 1))
            outputs = tf.keras.layers.Lambda(lambda x: tf.ones((tf.shape(x)[0], 1)))(inputs)
            model = tf.keras.Model(inputs, outputs)

            report = evaluate_hard_negatives(model, base, threshold=0.5)
            self.assertEqual(report["total"], 2)
            self.assertEqual(report["false_positives"], 2)


if __name__ == "__main__":
    unittest.main()
