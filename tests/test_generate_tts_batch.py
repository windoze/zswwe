import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.generate_tts_batch import generate_batch


class TestGenerateTTSBatch(unittest.TestCase):
    def test_generate_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lists_dir = Path(tmpdir) / "lists"
            output_dir = Path(tmpdir) / "out"
            lists_dir.mkdir()
            (lists_dir / "positives.txt").write_text("Hi Siri\n")
            (lists_dir / "hard_negatives.txt").write_text("Hi silly\n")
            (lists_dir / "easy_negatives.txt").write_text("open door\n")

            def fake_generate(text: str, out_dir: str, count: int):
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                paths = []
                for i in range(count):
                    path = Path(out_dir) / f"{i}.wav"
                    path.write_bytes(b"fake")
                    paths.append(str(path))
                return paths

            with mock.patch(
                "scripts.generate_tts_batch.generate_with_variations",
                side_effect=fake_generate,
            ):
                stats = generate_batch(lists_dir, output_dir, variations=2)

        self.assertEqual(stats["positives"], 2)
        self.assertEqual(stats["hard_negatives"], 2)
        self.assertEqual(stats["easy_negatives"], 2)


if __name__ == "__main__":
    unittest.main()
