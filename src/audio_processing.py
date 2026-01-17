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


def extract_mfcc(
    audio: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 40,
    n_fft: int = 480,
    hop_length: int = 160,
) -> np.ndarray:
    """Extract MFCC features and add channel dimension."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("numpy is required for extract_mfcc") from exc
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("librosa is required for extract_mfcc") from exc

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        center=False,
    )
    mfcc = np.nan_to_num(mfcc, nan=0.0, posinf=0.0, neginf=0.0)
    return mfcc.astype(np.float32)[..., None]


def preprocess_audio(
    path: str,
    target_sr: int = 16000,
    target_samples: int = 16000,
    n_mfcc: int = 40,
    n_fft: int = 480,
    hop_length: int = 160,
) -> np.ndarray | None:
    """Load, fix length, and extract MFCC features from an audio file."""
    try:
        audio = load_audio(path, target_sr=target_sr)
        audio = fix_length(audio, target_samples)
        return extract_mfcc(audio, sr=target_sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    except Exception:
        return None
