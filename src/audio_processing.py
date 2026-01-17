from __future__ import annotations


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio, resample, and convert to mono."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("numpy is required for load_audio") from exc
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("librosa is required for load_audio") from exc

    audio, _ = librosa.load(path, sr=target_sr, mono=True)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0)
    return audio.astype(np.float32)
