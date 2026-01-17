from __future__ import annotations

from typing import Iterable, List, Optional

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


def _count_syllables(word: str) -> int:
    phonemes = text_to_phonemes(word)
    return sum(1 for phoneme in phonemes if any(ch.isdigit() for ch in phoneme))


def generate_phrase_combinations(
    words: Iterable[str],
    target_syllable_count: int,
    target_phrase: Optional[str] = None,
    max_distance: int = 3,
) -> List[str]:
    normalized = _normalize_wordlist(words)
    if target_syllable_count <= 0:
        return []

    target_phonemes = text_to_phonemes(target_phrase) if target_phrase else None
    combinations = []

    for first in normalized:
        for second in normalized:
            if first == second:
                continue
            phrase = f"{first} {second}"
            syllables = _count_syllables(first) + _count_syllables(second)
            if syllables != target_syllable_count:
                continue
            if target_phonemes is not None:
                distance = phoneme_distance(target_phonemes, text_to_phonemes(phrase))
                if distance > max_distance:
                    continue
            combinations.append(phrase)

    return combinations


def generate_easy_negatives(
    wordlist: Iterable[str],
    count: int,
    target_phrase: str = "Hi Siri",
    min_distance: int = 4,
    seed: Optional[int] = None,
) -> List[str]:
    if count <= 0:
        return []

    if seed is not None:
        import random

        random.seed(seed)

    normalized = _normalize_wordlist(wordlist)
    base_phonemes = text_to_phonemes(target_phrase)
    easy = []
    seen = set()

    common_phrases = [
        "the weather",
        "open door",
        "good morning",
        "turn on lights",
        "play music",
    ]

    candidates = common_phrases + normalized

    import random

    random.shuffle(candidates)

    for phrase in candidates:
        if phrase in seen:
            continue
        distance = phoneme_distance(base_phonemes, text_to_phonemes(phrase))
        if distance >= min_distance:
            easy.append(phrase)
            seen.add(phrase)
        if len(easy) >= count:
            break

    return easy
