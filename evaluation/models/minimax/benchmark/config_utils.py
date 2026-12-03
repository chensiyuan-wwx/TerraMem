from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        if path.suffix.lower() in {'.yaml', '.yml'}:
            data = yaml.safe_load(f) or {}
        elif path.suffix.lower() == '.json':
            data = json.load(f)
        else:
            raise ValueError(f'Unsupported config format: {path.suffix}')
    return data


def resolve_path(value: str | None, base_dir: str | os.PathLike[str] | None = None) -> str | None:
    if not value:
        return value
    value = os.path.expandvars(os.path.expanduser(value))
    p = Path(value)
    if p.is_absolute() or base_dir is None:
        return str(p)
    return str((Path(base_dir) / p).resolve())
