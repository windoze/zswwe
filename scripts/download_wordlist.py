#!/usr/bin/env python3
import argparse
import re
import urllib.request


DEFAULT_URL = "https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english.txt"


def normalize_words(text: str) -> list[str]:
    words = []
    seen = set()
    for line in text.splitlines():
        line = line.strip().lower()
        line = re.sub(r"[^a-z]", "", line)
        if not line:
            continue
        if line in seen:
            continue
        seen.add(line)
        words.append(line)
    return words


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and normalize a word list.")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL to word list.")
    parser.add_argument("--output", default="data/wordlist.txt", help="Output path.")
    args = parser.parse_args()

    with urllib.request.urlopen(args.url) as response:
        text = response.read().decode("utf-8", errors="ignore")

    words = normalize_words(text)
    with open(args.output, "w", encoding="utf-8") as out_file:
        for word in words:
            out_file.write(f"{word}\n")

    print(f"Wrote {len(words)} words to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
