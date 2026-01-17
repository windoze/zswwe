from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class ModelConfig:
    input_shape: tuple[int, int, int] = (40, 98, 1)
    num_classes: int = 1
    base_filters: int = 16
    num_blocks: int = 4
    dropout_rate: float = 0.2
    learning_rate: float = 1e-3


def load_config(path: str | Path) -> ModelConfig:
    path = Path(path)
    if path.suffix.lower() in (".yml", ".yaml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("pyyaml is required to load YAML configs") from exc
        data = yaml.safe_load(path.read_text()) or {}
    else:
        data = json.loads(path.read_text() or "{}")
    return ModelConfig(**data)


def save_config(config: ModelConfig, path: str | Path) -> None:
    path = Path(path)
    payload = asdict(config)
    if path.suffix.lower() in (".yml", ".yaml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("pyyaml is required to save YAML configs") from exc
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
    else:
        path.write_text(json.dumps(payload, indent=2))
