import importlib.util
import unittest

from src.fine_tuning import prepare_for_fine_tuning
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


if __name__ == "__main__":
    unittest.main()
