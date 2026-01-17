import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.export import convert_to_tflite
from src.model import create_ds_cnn_model


class TestExport(unittest.TestCase):
    def test_convert_to_tflite(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmpdir:
            model = create_ds_cnn_model()
            model_path = Path(tmpdir) / "model.keras"
            model.save(model_path)

            output_path = Path(tmpdir) / "model.tflite"
            convert_to_tflite(model_path, output_path, quantize=False)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
