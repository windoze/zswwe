#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

from src.tts_generator import generate_with_variations


def _slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "phrase"


def load_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def generate_batch(
    lists_dir: Path,
    output_dir: Path,
    variations: int,
) -> dict[str, int]:
    categories = {
        "positives": "positives.txt",
        "hard_negatives": "hard_negatives.txt",
        "easy_negatives": "easy_negatives.txt",
    }
    stats = {}
    for category, filename in categories.items():
        phrases = load_list(lists_dir / filename)
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for phrase in phrases:
            phrase_dir = category_dir / _slugify(phrase)
            outputs = generate_with_variations(phrase, str(phrase_dir), variations)
            count += len(outputs)
        stats[category] = count
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate batch TTS audio from text lists.")
    parser.add_argument("--lists-dir", default="data", help="Directory containing text lists.")
    parser.add_argument("--output-dir", default="data/raw_tts", help="Output directory for audio.")
    parser.add_argument("--variations", type=int, default=3, help="Variations per phrase.")
    args = parser.parse_args()

    stats = generate_batch(Path(args.lists_dir), Path(args.output_dir), args.variations)
    for category, total in stats.items():
        print(f"{category}: {total} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
