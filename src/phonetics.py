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
