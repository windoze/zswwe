from __future__ import annotations

import os
import tempfile
from typing import Optional

from gtts import gTTS
from pydub import AudioSegment


def generate_gtts(text: str, output_path: str, lang: str = "en") -> bool:
    """Generate speech audio with gTTS and save as WAV."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = os.path.join(tmpdir, "tts.mp3")
            gTTS(text=text, lang=lang).save(mp3_path)
            audio = AudioSegment.from_file(mp3_path)
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "wb") as out_file:
                audio.export(out_file, format="wav")
        return os.path.isfile(output_path) and os.path.getsize(output_path) > 0
    except Exception:
        return False
