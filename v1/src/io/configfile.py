"""Decode the file formats shared by the model and template readers."""

import json
from pathlib import Path

import yaml


def read_config(path: str | Path) -> dict:
    """Load a UTF-8 YAML or JSON mapping without resolving any model or trade."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".yaml", ".yml", ".json"):
        raise ValueError(f"Expected a .yaml, .yml or .json configuration, got {path.name}.")
    with path.open(encoding="utf-8") as file:
        data = json.load(file) if suffix == ".json" else yaml.safe_load(file)
    if not isinstance(data, dict):
        raise TypeError(f"{path.name} must contain a configuration mapping.")
    return data
