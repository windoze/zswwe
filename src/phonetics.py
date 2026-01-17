from __future__ import annotations

from typing import List

from g2p_en import G2p


_G2P = G2p()


def _ensure_nltk_resources() -> None:
    try:
        import nltk
        from nltk.data import find

        for resource in (
            "taggers/averaged_perceptron_tagger",
            "taggers/averaged_perceptron_tagger_eng",
            "corpora/cmudict",
        ):
            try:
                find(resource)
            except LookupError:
                nltk.download(resource.split("/")[-1], quiet=True)
    except Exception:
        # If downloads fail, let g2p_en raise a clearer error.
        return


def text_to_phonemes(text: str) -> List[str]:
    """Convert text to a list of phonemes using g2p_en."""
    _ensure_nltk_resources()
    phonemes = _G2P(text)
    return [p for p in phonemes if p and not p.isspace()]


def phoneme_distance(phonemes1: List[str], phonemes2: List[str]) -> int:
    """Compute Levenshtein distance between two phoneme lists."""
    if not phonemes1:
        return len(phonemes2)
    if not phonemes2:
        return len(phonemes1)

    rows = len(phonemes1) + 1
    cols = len(phonemes2) + 1
    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if phonemes1[i - 1] == phonemes2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]
