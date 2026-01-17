#!/usr/bin/env python3
import argparse
import glob
import os
import sys

import librosa


def validate_audio_files(directory: str) -> tuple[int, list[str]]:
    errors = []
    files = glob.glob(os.path.join(directory, "**", "*.wav"), recursive=True)
    for path in files:
        try:
            audio, sr = librosa.load(path, sr=None, mono=True)
            duration = len(audio) / sr if sr else 0
            if duration <= 0:
                errors.append(f"{path}: zero duration")
        except Exception as exc:  # pragma: no cover - runtime guard
            errors.append(f"{path}: {exc}")
    return len(files), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate acoustic resource files.")
    parser.add_argument("--noise-dir", default="data/noise", help="Noise directory.")
    parser.add_argument("--rir-dir", default="data/rir", help="RIR directory.")
    args = parser.parse_args()

    status = 0
    for name, path in (("noise", args.noise_dir), ("rir", args.rir_dir)):
        if not os.path.isdir(path):
            print(f"Missing directory: {path}")
            status = 1
            continue
        count, errors = validate_audio_files(path)
        print(f"{name} files: {count}")
        if errors:
            status = 1
            print("Errors:")
            for err in errors:
                print(f"- {err}")

    if status == 0:
        print("Acoustic resources validated successfully.")
    return status


if __name__ == "__main__":
    sys.exit(main())
