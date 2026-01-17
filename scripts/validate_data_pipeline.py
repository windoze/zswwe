#!/usr/bin/env python3
import argparse
import time
from pathlib import Path
from typing import Optional

from src.data_pipeline import create_dataset


def validate_data_pipeline(
    data_dir: Path,
    batch_size: int = 8,
    subset: Optional[str] = None,
) -> dict[str, float]:
    ds = create_dataset(data_dir, batch_size=batch_size, shuffle=False, subset=subset)

    total = 0
    label_counts = {0: 0, 1: 0}
    start = time.time()
    for features, labels in ds:
        if tuple(features.shape[1:]) != (40, 98, 1):
            raise ValueError(f"Unexpected feature shape: {features.shape}")
        total += int(features.shape[0])
        for label in labels.numpy().tolist():
            label_counts[int(label)] += 1
    elapsed = time.time() - start

    if total == 0:
        raise ValueError("No samples yielded from data pipeline.")

    return {
        "total": float(total),
        "wake_word": float(label_counts[1]),
        "not_wake_word": float(label_counts[0]),
        "elapsed_sec": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate TF data pipeline.")
    parser.add_argument("--data-dir", default="dataset", help="Dataset root directory.")
    parser.add_argument("--subset", default=None, help="Subset name (train/val/test).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    args = parser.parse_args()

    stats = validate_data_pipeline(Path(args.data_dir), batch_size=args.batch_size, subset=args.subset)
    print(f"Total samples: {int(stats['total'])}")
    print(f"Wake word: {int(stats['wake_word'])}")
    print(f"Not wake word: {int(stats['not_wake_word'])}")
    print(f"Elapsed: {stats['elapsed_sec']:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
