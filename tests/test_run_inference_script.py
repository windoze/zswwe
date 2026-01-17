import importlib.util
import unittest
from unittest import mock

from scripts import run_inference


class TestRunInferenceScript(unittest.TestCase):
    def test_run_inference_dry_run(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is required for this test")
        args = [
            "run_inference.py",
            "--dry-run",
            "--max-iterations",
            "2",
        ]
        with mock.patch("sys.argv", args):
            self.assertEqual(run_inference.main(), 0)


if __name__ == "__main__":
    unittest.main()
