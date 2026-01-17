import importlib.util
import tempfile
import unittest

from src.audio_processing import extract_mfcc, fix_length, load_audio, preprocess_audio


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

    def test_fix_length_pad_and_crop(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is required for this test")
        import numpy as np

        audio = np.arange(6, dtype=np.float32)
        padded = fix_length(audio, 10)
        self.assertEqual(len(padded), 10)
        np.testing.assert_array_equal(padded[2:8], audio)

        audio_long = np.arange(10, dtype=np.float32)
        cropped = fix_length(audio_long, 6)
        self.assertEqual(len(cropped), 6)
        np.testing.assert_array_equal(cropped, audio_long[2:8])

    def test_extract_mfcc_shape(self) -> None:
        if (
            importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("librosa") is None
        ):
            self.skipTest("numpy and librosa are required for this test")
        import numpy as np

        sr = 16000
        audio = np.random.normal(scale=0.1, size=sr).astype(np.float32)
        mfcc = extract_mfcc(audio, sr=sr, n_mfcc=40, n_fft=480, hop_length=160)
        self.assertEqual(mfcc.shape[0], 40)
        self.assertEqual(mfcc.shape[-1], 1)
        self.assertFalse(np.isnan(mfcc).any())

    def test_preprocess_audio_pipeline(self) -> None:
        if (
            importlib.util.find_spec("numpy") is None
            or importlib.util.find_spec("soundfile") is None
            or importlib.util.find_spec("librosa") is None
        ):
            self.skipTest("numpy, soundfile, and librosa are required for this test")
        import numpy as np
        import soundfile as sf

        sr = 16000
        audio = np.random.normal(scale=0.1, size=8000).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, audio, sr)
            features = preprocess_audio(tmp.name)
        self.assertIsNotNone(features)
        self.assertEqual(features.shape, (40, 98, 1))

        with tempfile.NamedTemporaryFile() as tmp:
            tmp.write(b"not audio")
            tmp.flush()
            self.assertIsNone(preprocess_audio(tmp.name))


if __name__ == "__main__":
    unittest.main()
