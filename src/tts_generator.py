from __future__ import annotations

import os
import tempfile
from typing import List, Optional

from gtts import gTTS
from pydub import AudioSegment
import pyttsx3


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

    try:
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        voice_ids = list(range(len(voices))) if voices else [0]
    except Exception:
        voice_ids = [0]

    for index in range(count):
        use_gtts = index % 2 == 0
        speed = speeds[index % len(speeds)]
        output_path = os.path.join(output_dir, f"tts_{index}.wav")

        success = False
        if use_gtts:
            success = generate_gtts(text, output_path)
        else:
            voice_id = voice_ids[index % len(voice_ids)]
            success = generate_pyttsx3(text, output_path, voice_id=voice_id)

        if success:
            _apply_speed_variation(output_path, speed)
            outputs.append(output_path)

    return outputs
