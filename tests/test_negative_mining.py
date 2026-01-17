import unittest

from src.negative_mining import find_hard_negatives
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


if __name__ == "__main__":
    unittest.main()
