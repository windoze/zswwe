import tempfile
import unittest

import numpy as np
import soundfile as sf

from src.audio_augmentation import apply_reverb


class TestAudioAugmentation(unittest.TestCase):
    def test_apply_reverb(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, False)
        audio = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
        rir = np.zeros(256, dtype=np.float32)
        rir[0] = 1.0
        rir[50] = 0.5

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, rir, sr)
            output = apply_reverb(audio, tmp.name)

        self.assertEqual(output.shape, audio.shape)
        self.assertGreater(np.abs(output).sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
