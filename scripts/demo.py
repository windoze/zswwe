#!/usr/bin/env python3
import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Demo the wake word pipeline.")
    parser.add_argument("--text", default="Hi Siri", help="Wake word text to synthesize.")
    parser.add_argument("--output-dir", default="data/demo", help="Output directory for demo files.")
    parser.add_argument("--model-path", default="models/wake_word.tflite", help="TFLite model path.")
    parser.add_argument("--dry-run", action="store_true", help="Skip audio generation and exit.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"Demo dry-run complete. Output dir: {output_dir}")
        return 0

    from src.tts_generator import generate_with_variations
    from src.audio_augmentation import augment_audio
    from src.audio_processing import preprocess_audio
    from src.inference import WakeWordDetector
    import librosa
    import matplotlib.pyplot as plt
    import numpy as np
    import soundfile as sf

    tts_paths = generate_with_variations(args.text, str(output_dir / "tts"), count=1)
    if not tts_paths:
        print("TTS generation failed.")
        return 1
    tts_path = Path(tts_paths[0])

    clean, sr = librosa.load(tts_path, sr=None, mono=True)
    config = {
        "sample_rate": sr,
        "rir_paths": [str(p) for p in Path("data/rir").rglob("*.wav")],
        "noise_paths": [str(p) for p in Path("data/noise").rglob("*.wav")],
        "snr_range": (5, 20),
    }
    augmented = augment_audio(clean, config)
    aug_path = output_dir / "augmented.wav"
    sf.write(aug_path, augmented, sr)

    def _plot(audio, title, ax):
        spec = librosa.amplitude_to_db(np.abs(librosa.stft(y=audio)), ref=np.max)
        img = librosa.display.specshow(spec, sr=sr, x_axis="time", y_axis="hz", ax=ax)
        ax.set_title(title)
        return img

    import librosa.display

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    img1 = _plot(clean, "Clean TTS", axes[0])
    img2 = _plot(augmented, "Augmented", axes[1])
    fig.colorbar(img1, ax=axes[0], format="%+2.0f dB")
    fig.colorbar(img2, ax=axes[1], format="%+2.0f dB")
    fig.tight_layout()
    spec_path = output_dir / "spectrogram.png"
    fig.savefig(spec_path, dpi=150)
    plt.close(fig)

    if Path(args.model_path).exists():
        detector = WakeWordDetector(args.model_path)
        features = preprocess_audio(str(aug_path))
        if features is not None:
            score = detector.predict(features)
            print(f"Inference score: {score:.3f}")
    else:
        print("Model not found; skipping inference.")

    print(f"Demo outputs saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
