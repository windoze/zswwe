#!/usr/bin/env python3
import argparse
from pathlib import Path

import librosa
import soundfile as sf

from src.audio_augmentation import augment_audio


def augment_batch(input_dir: Path, output_dir: Path, config: dict) -> dict[str, int]:
    input_files = list(input_dir.rglob("*.wav"))
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(input_files)
    success = 0
    failed = 0

    for path in input_files:
        try:
            audio, sr = librosa.load(path, sr=None, mono=True)
            augmented = augment_audio(audio, {**config, "sample_rate": sr})
            rel_path = path.relative_to(input_dir)
            out_path = output_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_path, augmented, sr)
            success += 1
        except Exception:
            failed += 1

    return {"total": total, "success": success, "failed": failed}


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch augment TTS audio files.")
    parser.add_argument("--input-dir", default="data/raw_tts", help="Input directory.")
    parser.add_argument("--output-dir", default="data/augmented", help="Output directory.")
    parser.add_argument("--noise-dir", default="data/noise", help="Noise directory.")
    parser.add_argument("--rir-dir", default="data/rir", help="RIR directory.")
    args = parser.parse_args()

    config = {
        "noise_paths": [str(p) for p in Path(args.noise_dir).rglob("*.wav")],
        "rir_paths": [str(p) for p in Path(args.rir_dir).rglob("*.wav")],
        "snr_range": (5, 20),
    }
    stats = augment_batch(Path(args.input_dir), Path(args.output_dir), config)
    print(f"Total: {stats['total']}, Success: {stats['success']}, Failed: {stats['failed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
