from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Union


def _list_files(directory: Path) -> List[Path]:
    return [p for p in directory.rglob("*") if p.is_file()]


def _sample(files: List[Path], count: int) -> List[Path]:
    if not files or count <= 0:
        return []
    if len(files) >= count:
        return random.sample(files, count)
    return [random.choice(files) for _ in range(count)]


def balance_dataset(
    positive_dir: Union[str, Path],
    negative_dirs: Union[Dict[str, Union[str, Path]], List[Union[str, Path]]],
    target_ratio: float = 0.5,
    seed: int = 42,
) -> Dict[str, List[Path]]:
    """Balance positive and negative samples with optional up/down-sampling."""
    random.seed(seed)

    positive_files = _list_files(Path(positive_dir))

    if isinstance(negative_dirs, dict):
        hard_dir = Path(negative_dirs.get("hard", ""))
        easy_dir = Path(negative_dirs.get("easy", ""))
    else:
        hard_dir = Path(negative_dirs[0]) if len(negative_dirs) > 0 else Path()
        easy_dir = Path(negative_dirs[1]) if len(negative_dirs) > 1 else Path()

    hard_files = _list_files(hard_dir) if hard_dir else []
    easy_files = _list_files(easy_dir) if easy_dir else []

    total = max(len(positive_files), len(hard_files) + len(easy_files))
    total = total if total > 0 else 0
    positive_target = int(total * target_ratio)
    negative_target = total - positive_target
    hard_target = negative_target // 2
    easy_target = negative_target - hard_target

    balanced = {
        "positives": _sample(positive_files, positive_target),
        "hard_negatives": _sample(hard_files, hard_target),
        "easy_negatives": _sample(easy_files, easy_target),
    }
    return balanced
