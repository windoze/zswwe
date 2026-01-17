import os
import tempfile
import unittest
import wave
from unittest import mock

from pydub import AudioSegment

from src.tts_generator import generate_gtts


class TestTTSGenerator(unittest.TestCase):
    def test_generate_gtts_writes_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "sample.wav")

            with mock.patch("src.tts_generator.gTTS") as fake_gtts, mock.patch(
                "src.tts_generator.AudioSegment.from_file"
            ) as fake_from_file:
                def _write_fake(path: str) -> None:
                    with open(path, "wb") as fake_file:
                        fake_file.write(b"FAKE")

                fake_gtts.return_value.save.side_effect = _write_fake
                fake_from_file.return_value = AudioSegment.silent(duration=1000)

                success = generate_gtts("hello world", out_path)

            self.assertTrue(success)
            self.assertTrue(os.path.isfile(out_path))
            with wave.open(out_path, "rb") as wf:
                duration = wf.getnframes() / float(wf.getframerate())
                self.assertGreater(duration, 0.5)
                self.assertLess(duration, 5.0)


if __name__ == "__main__":
    unittest.main()
