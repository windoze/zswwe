#!/usr/bin/env python3
import argparse
from pathlib import Path

from src.negative_mining import find_hard_negatives, generate_easy_negatives


def load_wordlist(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def generate_text_lists(
    wake_word: str,
    wordlist: list[str],
    output_dir: Path,
) -> dict[str, list[str]]:
    positives = [wake_word]
    hard_negatives = find_hard_negatives(wake_word, wordlist, max_distance=2)
    easy_negatives = generate_easy_negatives(wordlist, count=20, target_phrase=wake_word)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "positives.txt").write_text("\n".join(positives) + "\n")
    (output_dir / "hard_negatives.txt").write_text("\n".join(hard_negatives) + "\n")
    (output_dir / "easy_negatives.txt").write_text("\n".join(easy_negatives) + "\n")

    return {
        "positives": positives,
        "hard_negatives": hard_negatives,
        "easy_negatives": easy_negatives,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate text lists for wake word training.")
    parser.add_argument("wake_word", help="Target wake word/phrase (e.g., 'Hi Siri').")
    parser.add_argument("--wordlist", default="data/wordlist.txt", help="Path to wordlist.")
    parser.add_argument("--output-dir", default="data", help="Output directory for text lists.")
    args = parser.parse_args()

    wordlist = load_wordlist(Path(args.wordlist))
    lists = generate_text_lists(args.wake_word, wordlist, Path(args.output_dir))

    for name, items in lists.items():
        print(f"{name}: {len(items)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
