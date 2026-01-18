#!/usr/bin/env python3
import importlib
import sys


DEPENDENCIES = [
    "tensorflow",
    "librosa",
    "g2p_en",
    "audiomentations",
    "pydub",
    "soundfile",
    "gtts",
    "pyttsx3",
    "sklearn",
    "pyaudio",
    "numpy",
    "scipy",
    "matplotlib",
    "boto3",
    "azure.cognitiveservices.speech",
]


def main() -> int:
    failed = []
    for module_name in DEPENDENCIES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"{module_name}=={version}")
        except Exception as exc:  # pragma: no cover - best effort reporting
            failed.append((module_name, str(exc)))

    if failed:
        print("Missing or failed imports:")
        for module_name, err in failed:
            print(f"- {module_name}: {err}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
