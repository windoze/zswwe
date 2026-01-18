#!/usr/bin/env python3
import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def plot_spectrogram(audio: np.ndarray, sr: int, ax, title: str) -> None:
    spec = librosa.amplitude_to_db(np.abs(librosa.stft(y=audio)), ref=np.max)
    img = librosa.display.specshow(spec, sr=sr, x_axis="time", y_axis="hz", ax=ax)
    ax.set_title(title)
    plt.colorbar(img, ax=ax, format="%+2.0f dB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize clean vs augmented spectrograms.")
    parser.add_argument("--clean", required=True, help="Path to clean audio file.")
    parser.add_argument("--augmented", required=True, help="Path to augmented audio file.")
    parser.add_argument(
        "--output", default="data/augmentation_comparison.png", help="Output image path."
    )
    args = parser.parse_args()

    clean, sr = librosa.load(args.clean, sr=None, mono=True)
    augmented, _ = librosa.load(args.augmented, sr=sr, mono=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    plot_spectrogram(clean, sr, axes[0], "Clean TTS")
    plot_spectrogram(augmented, sr, axes[1], "Augmented")
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved spectrogram comparison to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
