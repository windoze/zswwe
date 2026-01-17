import unittest
from unittest import mock

from scripts import demo


class TestDemoScript(unittest.TestCase):
    def test_demo_dry_run(self) -> None:
        args = ["demo.py", "--dry-run"]
        with mock.patch("sys.argv", args):
            self.assertEqual(demo.main(), 0)


if __name__ == "__main__":
    unittest.main()
