import tempfile
import unittest

import numpy as np
import soundfile as sf

import glob

from src.audio_augmentation import (
    add_background_noise,
    apply_air_absorption,
    apply_reverb,
    augment_audio,
)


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

    def test_apply_air_absorption(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, False)
        low = 0.2 * np.sin(2 * np.pi * 200 * t)
        high = 0.2 * np.sin(2 * np.pi * 4000 * t)
        audio = (low + high).astype(np.float32)

        filtered = apply_air_absorption(audio, distance_meters=5.0, sample_rate=sr)

        fft_before = np.abs(np.fft.rfft(audio))
        fft_after = np.abs(np.fft.rfft(filtered))
        freqs = np.fft.rfftfreq(audio.size, d=1.0 / sr)

        low_band = freqs < 1000
        high_band = freqs > 3000

        high_ratio = fft_after[high_band].mean() / fft_before[high_band].mean()
        low_ratio = fft_after[low_band].mean() / fft_before[low_band].mean()

        self.assertLess(high_ratio, low_ratio)

    def test_augment_audio_pipeline(self) -> None:
        sr = 16000
        audio = np.random.normal(scale=0.05, size=sr).astype(np.float32)
        rir_paths = glob.glob("data/rir/**/*.wav", recursive=True)
        noise_paths = glob.glob("data/noise/**/*.wav", recursive=True)
        self.assertTrue(rir_paths)
        self.assertTrue(noise_paths)
        config = {
            "sample_rate": sr,
            "rir_paths": rir_paths,
            "noise_paths": noise_paths,
            "snr_range": (5, 20),
            "rir_prob": 0.8,
            "noise_prob": 0.8,
            "air_prob": 0.5,
        }
        augmented = augment_audio(audio, config)
        self.assertEqual(augmented.shape, audio.shape)
        self.assertGreater(np.abs(augmented - audio).sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
