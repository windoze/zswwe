from __future__ import annotations

import os
import random
import tempfile
from typing import Callable, List, Optional
from xml.sax.saxutils import escape

from gtts import gTTS
from pydub import AudioSegment
import pyttsx3

_INTONATION_VARIANTS = ["neutral", "question", "rising", "falling"]


def generate_gtts(text: str, output_path: str, lang: str = "en", tld: str = "com") -> bool:
    """Generate speech audio with gTTS and save as WAV."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = os.path.join(tmpdir, "tts.mp3")
            gTTS(text=text, lang=lang, tld=tld).save(mp3_path)
            audio = AudioSegment.from_file(mp3_path)
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "wb") as out_file:
                audio.export(out_file, format="wav")
        return os.path.isfile(output_path) and os.path.getsize(output_path) > 0
    except Exception:
        return False


def generate_pyttsx3(text: str, output_path: str, voice_id: int = 0) -> bool:
    """Generate speech audio with pyttsx3 and save as WAV."""
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        if voices:
            index = max(0, min(voice_id, len(voices) - 1))
            engine.setProperty("voice", voices[index].id)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        engine.save_to_file(text, output_path)
        engine.runAndWait()
        return os.path.isfile(output_path) and os.path.getsize(output_path) > 0
    except Exception:
        return False


def _normalize_question(text: str) -> str:
    stripped = text.rstrip()
    if stripped.endswith("?"):
        return text
    return stripped + "?"


def _build_azure_ssml(text: str, voice_name: Optional[str], variant: str) -> str:
    escaped_text = escape(text)
    pitch: Optional[str] = None
    if variant == "question":
        escaped_text = escape(_normalize_question(text))
        pitch = "+8%"
    elif variant == "rising":
        pitch = "+12%"
    elif variant == "falling":
        pitch = "-10%"
    if pitch:
        escaped_text = f'<prosody pitch="{pitch}">{escaped_text}</prosody>'
    if voice_name:
        escaped_text = f'<voice name="{escape(voice_name)}">{escaped_text}</voice>'
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xml:lang="en-US">{escaped_text}</speak>'
    )


def generate_azure_tts(
    text: str,
    output_path: str,
    voice_name: Optional[str] = None,
    speech_key: Optional[str] = None,
    speech_region: Optional[str] = None,
    variant: Optional[str] = None,
) -> bool:
    """Generate speech audio with Azure TTS and save as WAV."""
    speech_key = speech_key or os.environ.get("AZURE_SPEECH_KEY")
    speech_region = speech_region or os.environ.get("AZURE_SPEECH_REGION")
    if not speech_key or not speech_region:
        return False
    try:
        import azure.cognitiveservices.speech as speechsdk
    except Exception:
        return False
    try:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        speech_config = speechsdk.SpeechConfig(subscription=speech_key, region=speech_region)
        speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
        )
        if voice_name:
            speech_config.speech_synthesis_voice_name = voice_name
        audio_config = speechsdk.audio.AudioOutputConfig(filename=output_path)
        synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)
        variant = (variant or "neutral").lower()
        if variant != "neutral":
            ssml = _build_azure_ssml(text, voice_name, variant)
            result = synthesizer.speak_ssml_async(ssml).get()
        else:
            result = synthesizer.speak_text_async(text).get()
        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            return False
        return os.path.isfile(output_path) and os.path.getsize(output_path) > 0
    except Exception:
        return False


def _split_env_list(*keys: str) -> List[str]:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _azure_voice_names() -> List[Optional[str]]:
    if not (os.environ.get("AZURE_SPEECH_KEY") and os.environ.get("AZURE_SPEECH_REGION")):
        return []
    try:
        import azure.cognitiveservices.speech  # noqa: F401
    except Exception:
        return []
    names = _split_env_list("AZURE_TTS_VOICE_NAMES", "AZURE_SPEECH_VOICE_NAMES")
    return names if names else [None]


def _pyttsx3_voice_ids() -> List[int]:
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        return list(range(len(voices))) if voices else [0]
    except Exception:
        return [0]


def _apply_speed_variation(path: str, speed: float) -> None:
    if speed == 1.0:
        return
    with open(path, "rb") as in_file:
        audio = AudioSegment.from_file(in_file)
    altered = audio._spawn(audio.raw_data, overrides={"frame_rate": int(audio.frame_rate * speed)})
    altered = altered.set_frame_rate(audio.frame_rate)
    with open(path, "wb") as out_file:
        altered.export(out_file, format="wav")


def generate_with_variations(text: str, output_dir: str, count: int) -> List[str]:
    if count <= 0:
        return []

    os.makedirs(output_dir, exist_ok=True)
    speeds = [0.9, 1.0, 1.1]
    outputs = []
    rng = random.Random()

    Engine = Callable[[str, str, Optional[str]], bool]
    engines: List[tuple[Engine, bool]] = [(lambda t, p, v=None: generate_gtts(t, p), False)]
    for voice_name in _azure_voice_names():
        engines.append(
            (lambda t, p, variant=None, v=voice_name: generate_azure_tts(t, p, voice_name=v, variant=variant), True)
        )
    for voice_id in _pyttsx3_voice_ids():
        engines.append(
            (lambda t, p, variant=None, v=voice_id: generate_pyttsx3(t, p, voice_id=v), False)
        )

    for index in range(count):
        speed = speeds[index % len(speeds)]
        output_path = os.path.join(output_dir, f"tts_{index}.wav")

        engine, supports_variants = engines[index % len(engines)]
        variant = rng.choice(_INTONATION_VARIANTS) if supports_variants else None
        success = engine(text, output_path, variant)

        if success:
            _apply_speed_variation(output_path, speed)
            outputs.append(output_path)

    return outputs
