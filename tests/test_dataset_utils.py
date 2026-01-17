import tempfile
import unittest
from pathlib import Path

from src.dataset_utils import balance_dataset, split_dataset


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

    def test_split_dataset_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            source = base / "source"
            source.mkdir()
            for class_name in ("wake_word", "not_wake_word"):
                class_dir = source / class_name
                class_dir.mkdir()
                for i in range(3):
                    (class_dir / f"phrase{i}__a.wav").write_text("x")
                    (class_dir / f"phrase{i}__b.wav").write_text("x")

            output = base / "output"
            splits = split_dataset(source, output, ratios=(0.6, 0.2, 0.2))

            all_files = splits["train"] + splits["val"] + splits["test"]
            self.assertEqual(len(all_files), len(set(all_files)))

            def keys(paths):
                return {p.stem.split("__")[0] for p in paths}

            self.assertTrue(keys(splits["train"]).isdisjoint(keys(splits["val"])))
            self.assertTrue(keys(splits["train"]).isdisjoint(keys(splits["test"])))
            self.assertTrue(keys(splits["val"]).isdisjoint(keys(splits["test"])))


if __name__ == "__main__":
    unittest.main()
