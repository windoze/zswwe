from __future__ import annotations

from typing import Iterable, List

from src.phonetics import phoneme_distance, text_to_phonemes


def _normalize_wordlist(wordlist: Iterable[str]) -> List[str]:
    seen = set()
    normalized = []
    for word in wordlist:
        word = word.strip()
        if not word:
            continue
        if word in seen:
            continue
        seen.add(word)
        normalized.append(word)
    return normalized


def find_hard_negatives(
    target_phrase: str, wordlist: Iterable[str], max_distance: int = 2
) -> List[str]:
    target_words = target_phrase.strip().split()
    if not target_words:
        return []

    prefix = " ".join(target_words[:-1]).strip()
    target_phonemes = text_to_phonemes(target_phrase)

    candidates = []
    for word in _normalize_wordlist(wordlist):
        phrase = f"{prefix} {word}".strip() if prefix else word
        distance = phoneme_distance(target_phonemes, text_to_phonemes(phrase))
        if distance <= max_distance:
            candidates.append((distance, phrase))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [phrase for _, phrase in candidates]
