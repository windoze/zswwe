import importlib.util
import unittest

from src.model import create_ds_cnn_model, depthwise_separable_block


class TestModel(unittest.TestCase):
    def test_depthwise_separable_block_shape(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import tensorflow as tf

        inputs = tf.keras.Input(shape=(40, 98, 1))
        outputs = depthwise_separable_block(inputs, filters=16)
        model = tf.keras.Model(inputs, outputs)
        self.assertEqual(model.output_shape, (None, 40, 98, 16))

    def test_create_ds_cnn_model_parameters(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import tensorflow as tf

        model = create_ds_cnn_model(input_shape=(40, 98, 1), num_classes=1)
        self.assertEqual(model.output_shape, (None, 1))
        self.assertLess(model.count_params(), 50000)


if __name__ == "__main__":
    unittest.main()
