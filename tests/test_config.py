import json
import tempfile
import unittest
from pathlib import Path

from src.config import ModelConfig, load_config, save_config


class TestConfig(unittest.TestCase):
    def test_default_config(self) -> None:
        cfg = ModelConfig()
        self.assertEqual(cfg.input_shape, (40, 98, 1))
        self.assertEqual(cfg.num_classes, 1)

    def test_save_and_load_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.json"
            cfg = ModelConfig(base_filters=24, num_blocks=3)
            save_config(cfg, path)
            loaded = load_config(path)
            self.assertEqual(loaded.base_filters, 24)
            self.assertEqual(loaded.num_blocks, 3)
            self.assertEqual(json.loads(path.read_text())["base_filters"], 24)


if __name__ == "__main__":
    unittest.main()
