import os
import tempfile
import unittest
import wave
from unittest import mock

from pydub import AudioSegment

from src.tts_generator import (
    _build_azure_ssml,
    generate_azure_tts,
    generate_gtts,
    generate_pyttsx3,
    generate_with_variations,
)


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

    def test_generate_pyttsx3_writes_wav(self) -> None:
        class FakeVoice:
            def __init__(self, voice_id: str) -> None:
                self.id = voice_id

        class FakeEngine:
            def __init__(self) -> None:
                self.voice_id = "voice0"

            def getProperty(self, name: str):
                if name == "voices":
                    return [FakeVoice("voice0"), FakeVoice("voice1")]
                return None

            def setProperty(self, name: str, value):
                if name == "voice":
                    self.voice_id = value

            def save_to_file(self, text: str, path: str) -> None:
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    payload = (b"\x01\x02" if self.voice_id == "voice0" else b"\x03\x04")
                    wf.writeframes(payload * 100)

            def runAndWait(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch(
            "src.tts_generator.pyttsx3.init", return_value=FakeEngine()
        ):
            out1 = os.path.join(tmpdir, "voice0.wav")
            out2 = os.path.join(tmpdir, "voice1.wav")
            self.assertTrue(generate_pyttsx3("hello", out1, voice_id=0))
            self.assertTrue(generate_pyttsx3("hello", out2, voice_id=1))
            with open(out1, "rb") as f1, open(out2, "rb") as f2:
                self.assertNotEqual(f1.read(), f2.read())

    def test_generate_with_variations(self) -> None:
        def fake_write(path: str, payload: bytes) -> bool:
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(payload * 100)
            return True

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(
            os.environ,
            {"AZURE_SPEECH_KEY": "", "AZURE_SPEECH_REGION": "", "AZURE_TTS_VOICE_NAMES": ""},
            clear=False,
        ), mock.patch(
            "src.tts_generator.generate_gtts",
            side_effect=lambda text, path: fake_write(path, b"\x01\x02"),
        ), mock.patch(
            "src.tts_generator.generate_pyttsx3",
            side_effect=lambda text, path, voice_id=0: fake_write(path, b"\x03\x04"),
        ):
            outputs = generate_with_variations("hello", tmpdir, count=4)
            self.assertEqual(len(outputs), 4)
            self.assertTrue(all(os.path.isfile(path) for path in outputs))
            with open(outputs[0], "rb") as f1, open(outputs[1], "rb") as f2:
                self.assertNotEqual(f1.read(), f2.read())

    def test_generate_azure_tts_without_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(
            os.environ,
            {"AZURE_SPEECH_KEY": "", "AZURE_SPEECH_REGION": ""},
            clear=False,
        ):
            out_path = os.path.join(tmpdir, "azure.wav")
            self.assertFalse(generate_azure_tts("hello", out_path))

    def test_build_azure_ssml_variants(self) -> None:
        base = _build_azure_ssml("hello", None, "neutral")
        self.assertIn("hello", base)
        question = _build_azure_ssml("hello", None, "question")
        self.assertIn("hello?", question)
        self.assertIn('pitch="+8%"', question)
        rising = _build_azure_ssml("hello", None, "rising")
        self.assertIn('pitch="+12%"', rising)
        falling = _build_azure_ssml("hello", None, "falling")
        self.assertIn('pitch="-10%"', falling)


if __name__ == "__main__":
    unittest.main()
