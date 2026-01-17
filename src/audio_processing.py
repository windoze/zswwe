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


def fix_length(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Center-pad or center-crop audio to a fixed length."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("numpy is required for fix_length") from exc

    current = int(audio.shape[0])
    if current == target_samples:
        return audio.astype(np.float32)
    if current < target_samples:
        total_pad = target_samples - current
        left = total_pad // 2
        right = total_pad - left
        padded = np.pad(audio, (left, right), mode="constant")
        return padded.astype(np.float32)

    start = max(0, (current - target_samples) // 2)
    cropped = audio[start : start + target_samples]
    return cropped.astype(np.float32)
