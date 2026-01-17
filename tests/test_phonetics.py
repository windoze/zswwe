import unittest

from src.phonetics import phoneme_distance, text_to_phonemes


class TestPhonetics(unittest.TestCase):
    def test_hi_siri_phonemes(self) -> None:
        expected = ["HH", "AY1", "S", "IH1", "R", "IY0"]
        self.assertEqual(text_to_phonemes("Hi Siri"), expected)

    def test_hello_world_phonemes(self) -> None:
        expected = ["HH", "AH0", "L", "OW1", "W", "ER1", "L", "D"]
        self.assertEqual(text_to_phonemes("Hello World"), expected)

    def test_unknown_words(self) -> None:
        output = text_to_phonemes("Xyzzy")
        self.assertIsInstance(output, list)
        self.assertTrue(len(output) > 0)

    def test_phoneme_distance(self) -> None:
        self.assertEqual(phoneme_distance(["AH0"], ["AH0"]), 0)
        self.assertEqual(phoneme_distance(["AH0"], ["AH0", "B"]), 1)
        self.assertEqual(phoneme_distance(["AH0", "B"], ["AH0"]), 1)
        self.assertEqual(phoneme_distance([], ["AH0"]), 1)
        self.assertEqual(phoneme_distance([], []), 0)


if __name__ == "__main__":
    unittest.main()
