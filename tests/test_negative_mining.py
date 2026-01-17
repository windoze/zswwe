import unittest

from src.negative_mining import (
    find_hard_negatives,
    generate_easy_negatives,
    generate_phrase_combinations,
)
from src.phonetics import phoneme_distance, text_to_phonemes


class TestNegativeMining(unittest.TestCase):
    def test_find_hard_negatives_contains_expected(self) -> None:
        wordlist = ["silly", "serious", "ceiling", "banana", "siri"]
        results = find_hard_negatives("Hi Siri", wordlist, max_distance=2)
        self.assertIn("Hi silly", results)
        self.assertIn("Hi serious", results)

    def test_results_sorted_and_unique(self) -> None:
        wordlist = ["siri", "silly", "siri"]
        results = find_hard_negatives("Hi Siri", wordlist, max_distance=2)
        self.assertEqual(len(results), len(set(results)))
        target_phonemes = text_to_phonemes("Hi Siri")
        distances = [phoneme_distance(target_phonemes, text_to_phonemes(item)) for item in results]
        self.assertEqual(distances, sorted(distances))

    def test_generate_phrase_combinations(self) -> None:
        def syllable_count(text: str) -> int:
            return sum(1 for p in text_to_phonemes(text) if any(ch.isdigit() for ch in p))

        words = ["hi", "siri", "silly", "serious", "open"]
        target_count = syllable_count("hi") + syllable_count("siri")
        combos = generate_phrase_combinations(
            words, target_count, target_phrase="Hi Siri", max_distance=3
        )
        self.assertTrue(any("hi silly" == c for c in combos))
        for phrase in combos:
            self.assertEqual(len(phrase.split()), 2)

    def test_generate_easy_negatives(self) -> None:
        wordlist = ["banana", "window", "computer", "mountain", "river"]
        results = generate_easy_negatives(wordlist, count=3, seed=123)
        self.assertEqual(len(results), 3)
        base = text_to_phonemes("Hi Siri")
        for phrase in results:
            distance = phoneme_distance(base, text_to_phonemes(phrase))
            self.assertGreaterEqual(distance, 4)


if __name__ == "__main__":
    unittest.main()
