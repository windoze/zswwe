import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.export import convert_to_tflite
from src.inference import WakeWordDetector, benchmark_inference
from src.model import create_ds_cnn_model


class TestInference(unittest.TestCase):
    def test_wake_word_detector_predicts(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            model = create_ds_cnn_model()
            model_path = Path(tmpdir) / "model.keras"
            model.save(model_path)
            tflite_path = Path(tmpdir) / "model.tflite"
            convert_to_tflite(model_path, tflite_path)

            detector = WakeWordDetector(tflite_path)
            features = np.random.normal(size=(40, 98, 1)).astype(np.float32)
            score = detector.predict(features)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

            report = benchmark_inference(detector, features, num_runs=3)
            self.assertIn("mean_ms", report)


if __name__ == "__main__":
    unittest.main()
