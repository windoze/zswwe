import importlib.util
import unittest

from src.audio_input import AudioInputStream


class TestAudioInput(unittest.TestCase):
    def test_read_decodes_chunk(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is required for this test")
        import numpy as np

        stream = AudioInputStream(sample_rate=16000, chunk_size=4)
        samples = np.array([0, 32767, -32768, 16384], dtype=np.int16)
        stream._enqueue(samples.tobytes())
        audio = stream.read()
        self.assertEqual(audio.shape[0], 4)
        self.assertAlmostEqual(audio[1], 32767 / 32768.0, places=4)


if __name__ == "__main__":
    unittest.main()
