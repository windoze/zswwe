import importlib.util
import tempfile
import unittest

from src.audio_processing import load_audio


class TestAudioProcessing(unittest.TestCase):
    def test_load_audio_resample_and_mono(self) -> None:
        if (
            importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("soundfile") is None
            or importlib.util.find_spec("librosa") is None
        ):
            self.skipTest("numpy, soundfile, and librosa are required for this test")
        import numpy as np
        import soundfile as sf

        sr = 8000
        duration = 0.5
        t = np.linspace(0, duration, int(sr * duration), False)
        left = 0.1 * np.sin(2 * np.pi * 440 * t)
        right = 0.1 * np.sin(2 * np.pi * 220 * t)
        stereo = np.stack([left, right], axis=1).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, stereo, sr)
            audio = load_audio(tmp.name, target_sr=16000)

        self.assertEqual(audio.ndim, 1)
        self.assertEqual(len(audio), int(16000 * duration))


if __name__ == "__main__":
    unittest.main()
