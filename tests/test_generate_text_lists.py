import tempfile
import unittest
from pathlib import Path

from scripts.generate_text_lists import generate_text_lists, load_wordlist


class TestGenerateTextLists(unittest.TestCase):
    def test_generate_text_lists_end_to_end(self) -> None:
        wordlist = load_wordlist(Path("data/wordlist.txt"))
        with tempfile.TemporaryDirectory() as tmpdir:
            lists = generate_text_lists("Hi Siri", wordlist, Path(tmpdir))

        self.assertIn("positives", lists)
        self.assertIn("hard_negatives", lists)
        self.assertIn("easy_negatives", lists)
        self.assertTrue(any(item.lower() == "hi serious" for item in lists["hard_negatives"]))
        self.assertTrue(
            set(lists["easy_negatives"]).isdisjoint(set(lists["hard_negatives"]))
        )


if __name__ == "__main__":
    unittest.main()
