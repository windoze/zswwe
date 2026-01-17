import importlib.util
import unittest

from src.model import depthwise_separable_block


class TestModel(unittest.TestCase):
    def test_depthwise_separable_block_shape(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is required for this test")
        import tensorflow as tf

        inputs = tf.keras.Input(shape=(40, 98, 1))
        outputs = depthwise_separable_block(inputs, filters=16)
        model = tf.keras.Model(inputs, outputs)
        self.assertEqual(model.output_shape, (None, 40, 98, 16))


if __name__ == "__main__":
    unittest.main()
