import tempfile
import unittest

import numpy as np
import soundfile as sf

from src.audio_augmentation import add_background_noise, apply_reverb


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

    def test_add_background_noise(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, False)
        audio = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
        noise = np.random.normal(scale=0.1, size=sr).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, noise, sr)
            mixed = add_background_noise(audio, tmp.name, snr_db=10.0)

        self.assertEqual(mixed.shape, audio.shape)
        self.assertTrue(np.all(np.abs(mixed) <= 1.0))

        noise_component = mixed - audio
        signal_rms = np.sqrt(np.mean(audio**2))
        noise_rms = np.sqrt(np.mean(noise_component**2))
        snr = 20 * np.log10(signal_rms / noise_rms)
        self.assertGreaterEqual(snr, 8.0)
        self.assertLessEqual(snr, 12.0)


if __name__ == "__main__":
    unittest.main()
