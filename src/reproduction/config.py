"""Loading of the YAML configuration files under ``configs/``.

Configs are plain dictionaries on purpose: they are small, read-only and copied verbatim
into every run manifest, so a typed layer would add ceremony without catching anything
the run itself would not catch immediately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from reproduction import paths


def load_yaml(path: Path | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def _resolve(kind: str, name_or_path: str) -> Path:
    """``configs/<kind>/<name>.yaml`` unless an existing path is given."""
    p = Path(name_or_path)
    if p.exists():
        return p
    candidate = paths.CONFIGS_ROOT / kind / f"{name_or_path}.yaml"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"no {kind} config named {name_or_path!r} ({candidate})")


def load_experiment(name_or_path: str) -> dict[str, Any]:
    cfg = load_yaml(_resolve("experiments", name_or_path))
    cfg["_path"] = str(_resolve("experiments", name_or_path))
    return cfg


def load_model(name_or_path: str) -> dict[str, Any]:
    cfg = load_yaml(_resolve("models", name_or_path))
    for required in ("key", "repo_id", "revision"):
        if required not in cfg:
            raise ValueError(f"model config {name_or_path!r} lacks {required!r}")
    return cfg
