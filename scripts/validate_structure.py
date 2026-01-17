#!/usr/bin/env python3
import os
import sys


REQUIRED_DIRS = [
    "src",
    "data",
    "data/noise",
    "data/rir",
    "data/raw_tts",
    "data/augmented",
    "tests",
    "scripts",
    "failures",
    "models",
    "dataset",
    "dataset/train/wake_word",
    "dataset/train/not_wake_word",
    "dataset/val/wake_word",
    "dataset/val/not_wake_word",
    "dataset/test/wake_word",
    "dataset/test/not_wake_word",
]


def main() -> int:
    missing = []
    not_writable = []

    for rel_path in REQUIRED_DIRS:
        if not os.path.isdir(rel_path):
            missing.append(rel_path)
            continue
        if not os.access(rel_path, os.W_OK):
            not_writable.append(rel_path)

    if missing:
        print("Missing directories:")
        for item in missing:
            print(f"- {item}")
    if not_writable:
        print("Non-writable directories:")
        for item in not_writable:
            print(f"- {item}")

    if missing or not_writable:
        return 1

    print("All required directories exist and are writable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
