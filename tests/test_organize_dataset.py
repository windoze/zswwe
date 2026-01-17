import csv
import tempfile
import unittest
from pathlib import Path

from scripts.organize_dataset import organize_dataset


class TestOrganizeDataset(unittest.TestCase):
    def _make_samples(self, base: Path, category: str, phrases: list[str]) -> Path:
        cat_dir = base / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        for phrase in phrases:
            phrase_dir = cat_dir / phrase
            phrase_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(2):
                (phrase_dir / f"{phrase}_{idx}.wav").write_text("x")
        return cat_dir

    def test_organize_dataset_outputs_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            positives = self._make_samples(base, "positives", ["hi_siri", "hey_siri"])
            hard = self._make_samples(base, "hard", ["hi_silly", "hi_serious"])
            easy = self._make_samples(base, "easy", ["open_door", "weather"])
            output_dir = base / "dataset"

            counts = organize_dataset(
                positives, hard, easy, output_dir, ratios=(0.5, 0.25, 0.25), seed=7
            )

            self.assertEqual(set(counts.keys()), {"train", "val", "test"})
            for split in ("train", "val", "test"):
                manifest = output_dir / split / "manifest.csv"
                self.assertTrue(manifest.exists())
                with open(manifest, newline="", encoding="utf-8") as handle:
                    rows = list(csv.reader(handle))
                self.assertGreaterEqual(len(rows), 2)
                self.assertEqual(rows[0], ["path", "label"])

            def collect_phrases(split: str) -> set[str]:
                phrases = set()
                for path in (output_dir / split).rglob("*.wav"):
                    phrases.add(path.stem.split("__")[0])
                return phrases

            train_phrases = collect_phrases("train")
            val_phrases = collect_phrases("val")
            test_phrases = collect_phrases("test")
            self.assertTrue(train_phrases.isdisjoint(val_phrases))
            self.assertTrue(train_phrases.isdisjoint(test_phrases))
            self.assertTrue(val_phrases.isdisjoint(test_phrases))


if __name__ == "__main__":
    unittest.main()
