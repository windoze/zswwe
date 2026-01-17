import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.augment_audio_batch import augment_batch


class TestAugmentAudioBatch(unittest.TestCase):
    def test_augment_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = Path(tmpdir) / "raw"
            output_dir = Path(tmpdir) / "aug"
            input_dir.mkdir()
            audio = np.random.normal(scale=0.1, size=16000).astype(np.float32)
            input_path = input_dir / "sample.wav"
            sf.write(input_path, audio, 16000)

            config = {
                "noise_paths": [str(p) for p in Path("data/noise").rglob("*.wav")],
                "rir_paths": [str(p) for p in Path("data/rir").rglob("*.wav")],
                "snr_range": (5, 20),
            }
            stats = augment_batch(input_dir, output_dir, config)

            self.assertEqual(stats["total"], 1)
            self.assertEqual(stats["success"], 1)
            self.assertTrue((output_dir / "sample.wav").exists())


if __name__ == "__main__":
    unittest.main()
