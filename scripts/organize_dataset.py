#!/usr/bin/env python3
import argparse
import csv
import tempfile
from pathlib import Path
import shutil

from src.dataset_utils import balance_dataset, split_dataset


def _group_key(path: Path) -> str:
    parent = path.parent.name
    return parent or path.stem


def _copy_grouped(files: list[Path], target_dir: Path) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    used = set()
    copied = []
    for path in files:
        group = _group_key(path)
        base_name = f"{group}__{path.name}"
        candidate = base_name
        counter = 1
        while candidate in used:
            candidate = f"{group}__{counter}_{path.name}"
            counter += 1
        used.add(candidate)
        dest = target_dir / candidate
        shutil.copy2(path, dest)
        copied.append(dest)
    return copied


def _write_manifest(output_dir: Path, split: str) -> int:
    split_dir = output_dir / split
    rows = []
    for class_name, label in (("wake_word", 1), ("not_wake_word", 0)):
        class_dir = split_dir / class_name
        for path in class_dir.rglob("*.wav"):
            rel_path = path.relative_to(output_dir)
            rows.append((str(rel_path), label))

    manifest_path = split_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        for row in sorted(rows):
            writer.writerow(row)
    return len(rows)


def organize_dataset(
    positive_dir: Path,
    hard_negative_dir: Path,
    easy_negative_dir: Path,
    output_dir: Path,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, int]:
    balanced = balance_dataset(
        positive_dir,
        {"hard": hard_negative_dir, "easy": easy_negative_dir},
        target_ratio=0.5,
        seed=seed,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        staging = Path(tmpdir)
        pos_stage = staging / "wake_word"
        neg_stage = staging / "not_wake_word"

        _copy_grouped(balanced["positives"], pos_stage)
        _copy_grouped(balanced["hard_negatives"] + balanced["easy_negatives"], neg_stage)

        split_dataset(staging, output_dir, ratios=ratios, seed=seed)

    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = _write_manifest(output_dir, split)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Balance and split dataset into train/val/test.")
    parser.add_argument(
        "--positives-dir",
        default="data/augmented/positives",
        help="Directory containing positive samples.",
    )
    parser.add_argument(
        "--hard-negatives-dir",
        default="data/augmented/hard_negatives",
        help="Directory containing hard negative samples.",
    )
    parser.add_argument(
        "--easy-negatives-dir",
        default="data/augmented/easy_negatives",
        help="Directory containing easy negative samples.",
    )
    parser.add_argument("--output-dir", default="dataset", help="Output dataset directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    counts = organize_dataset(
        Path(args.positives_dir),
        Path(args.hard_negatives_dir),
        Path(args.easy_negatives_dir),
        Path(args.output_dir),
        seed=args.seed,
    )
    for split, count in counts.items():
        print(f"{split}: {count} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
