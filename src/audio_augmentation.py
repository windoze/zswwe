from __future__ import annotations

import numpy as np
import librosa
from scipy.signal import butter, fftconvolve, lfilter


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


def add_background_noise(audio: np.ndarray, noise_path: str, snr_db: float) -> np.ndarray:
    noise, _ = librosa.load(noise_path, sr=None, mono=True)
    if noise.size == 0:
        return audio

    if noise.size < audio.size:
        repeats = int(np.ceil(audio.size / noise.size))
        noise = np.tile(noise, repeats)
    start = 0
    if noise.size > audio.size:
        start = np.random.randint(0, noise.size - audio.size + 1)
    noise = noise[start : start + audio.size]

    signal_rms = np.sqrt(np.mean(audio**2)) if audio.size else 0.0
    noise_rms = np.sqrt(np.mean(noise**2)) if noise.size else 0.0
    if noise_rms == 0:
        return audio

    desired_noise_rms = signal_rms / (10 ** (snr_db / 20.0)) if signal_rms > 0 else 0.0
    if desired_noise_rms > 0:
        noise = noise * (desired_noise_rms / noise_rms)
    mixed = audio + noise
    mixed = np.clip(mixed, -1.0, 1.0)
    return mixed.astype(np.float32)


def apply_air_absorption(audio: np.ndarray, distance_meters: float, sample_rate: int = 16000) -> np.ndarray:
    if distance_meters <= 0:
        return audio
    cutoff = max(1000.0, 8000.0 / (1.0 + distance_meters))
    nyquist = sample_rate / 2.0
    norm_cutoff = min(cutoff / nyquist, 0.99)
    b, a = butter(4, norm_cutoff, btype="low")
    filtered = lfilter(b, a, audio)
    peak = np.max(np.abs(filtered)) if filtered.size else 0.0
    if peak > 0:
        filtered = filtered / peak
    return filtered.astype(np.float32)
