from __future__ import annotations

import numpy as np
import librosa
from scipy.signal import fftconvolve


def apply_reverb(audio: np.ndarray, rir_path: str) -> np.ndarray:
    """Convolve audio with a room impulse response."""
    rir, _ = librosa.load(rir_path, sr=None, mono=True)
    if rir.size == 0:
        return audio
    convolved = fftconvolve(audio, rir, mode="full")[: len(audio)]
    peak = np.max(np.abs(convolved)) if convolved.size else 0.0
    if peak > 0:
        convolved = convolved / peak
    return convolved.astype(np.float32)
