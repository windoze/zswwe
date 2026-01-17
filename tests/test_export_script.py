import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import export_model as export_script
from src.model import create_ds_cnn_model


class TestExportScript(unittest.TestCase):
    def test_export_script_runs(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmpdir:
            model = create_ds_cnn_model()
            model_path = Path(tmpdir) / "model.keras"
            model.save(model_path)

            args = [
                "export_model.py",
                "--model-path",
                str(model_path),
                "--output-dir",
                str(Path(tmpdir) / "out"),
            ]
            with mock.patch("sys.argv", args):
                self.assertEqual(export_script.main(), 0)
            self.assertTrue((Path(tmpdir) / "out" / "wake_word.tflite").exists())
            self.assertTrue((Path(tmpdir) / "out" / "wake_word_quant.tflite").exists())


if __name__ == "__main__":
    unittest.main()
