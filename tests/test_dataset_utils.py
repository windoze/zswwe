import tempfile
import unittest
from pathlib import Path

from src.dataset_utils import balance_dataset


class TestDatasetUtils(unittest.TestCase):
    def test_balance_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            pos_dir = base / "pos"
            hard_dir = base / "hard"
            easy_dir = base / "easy"
            pos_dir.mkdir()
            hard_dir.mkdir()
            easy_dir.mkdir()

            for i in range(4):
                (pos_dir / f"pos_{i}.wav").write_text("x")
            for i in range(2):
                (hard_dir / f"hard_{i}.wav").write_text("x")
                (easy_dir / f"easy_{i}.wav").write_text("x")

            balanced = balance_dataset(pos_dir, {"hard": hard_dir, "easy": easy_dir})

            self.assertEqual(len(balanced["positives"]), 2)
            self.assertEqual(len(balanced["hard_negatives"]), 1)
            self.assertEqual(len(balanced["easy_negatives"]), 1)


if __name__ == "__main__":
    unittest.main()
