import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

class TestIntegration(unittest.TestCase):
    def test_end_to_end_pipeline(self) -> None:
        required = ("numpy", "soundfile", "librosa", "tensorflow", "audiomentations")
        if any(importlib.util.find_spec(dep) is None for dep in required):
            self.skipTest("Required dependencies are missing for integration test")
        import numpy as np
        import soundfile as sf
        import tensorflow as tf
        from src.audio_augmentation import augment_audio
        from src.audio_processing import preprocess_audio
        from src.export import convert_to_tflite
        from src.inference import WakeWordDetector
        from src.model import create_ds_cnn_model
        from src.training import train_model
        from src.tts_generator import generate_with_variations

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            tts_dir = base / "tts"
            tts_dir.mkdir()

            def fake_write(text: str, out_path: str, voice_id: int = 0):
                audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
                sf.write(out_path, audio, 16000)
                return True

            with mock.patch.dict(
                os.environ,
                {"AZURE_SPEECH_KEY": "", "AZURE_SPEECH_REGION": "", "AZURE_TTS_VOICE_NAMES": ""},
                clear=False,
            ), mock.patch(
                "src.tts_generator.generate_gtts", side_effect=fake_write
            ), mock.patch(
                "src.tts_generator.generate_pyttsx3", side_effect=fake_write
            ), mock.patch("src.tts_generator._apply_speed_variation", return_value=None):
                outputs = generate_with_variations("hi siri", str(tts_dir), count=1)

            tts_path = Path(outputs[0])

            noise = np.random.normal(scale=0.05, size=16000).astype(np.float32)
            rir = np.zeros(256, dtype=np.float32)
            rir[0] = 1.0
            rir[50] = 0.3
            noise_path = base / "noise.wav"
            rir_path = base / "rir.wav"
            sf.write(noise_path, noise, 16000)
            sf.write(rir_path, rir, 16000)

            audio, sr = sf.read(tts_path)
            augmented = augment_audio(
                audio,
                {
                    "sample_rate": sr,
                    "rir_paths": [str(rir_path)],
                    "noise_paths": [str(noise_path)],
                    "snr_range": (5, 20),
                },
            )
            aug_path = base / "aug.wav"
            sf.write(aug_path, augmented, sr)

            features = preprocess_audio(str(aug_path))
            self.assertIsNotNone(features)

            model = create_ds_cnn_model()
            data = np.stack([features, features], axis=0)
            labels = np.array([1, 0], dtype=np.float32)
            train_ds = tf.data.Dataset.from_tensor_slices((data, labels)).batch(1)
            val_ds = tf.data.Dataset.from_tensor_slices((data, labels)).batch(1)
            train_model(model, train_ds, val_ds, epochs=1, output_dir=base, run_name="int")

            tflite_path = base / "model.tflite"
            convert_to_tflite(base / "int.keras", tflite_path)
            detector = WakeWordDetector(tflite_path)
            score = detector.predict(features)
            self.assertGreaterEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
