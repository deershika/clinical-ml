"""
file: experiments/exp001/modules/mlpy/util.py
role: shared helpers for seeding and experiment configuration handling.
why: keeps scripts thin and enforces a single source of truth for paths/configs.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import argparse
import numpy as np

try:  # optional dependency for more ergonomic config parsing
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None



@dataclass(frozen=True)
class ExperimentPaths:
    """Represents canonical IO directories for an experiment run."""
    input_dir: Path
    output_dir: Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Strongly typed view over config.yaml so scripts stay defensive."""

    seed: int
    train_filename: str
    test_filename: str
    preprocessed_train_filename: str
    preprocessed_test_filename: str
    model_filename: str
    predictions_filename: str
    id_col: str
    target: str
    features: tuple[str, ...]
    valid_size: float
    n_estimators: int
    model_type: str
    cv_folds: int
    cv_shuffle: bool
    model_params: dict[str, Any]


def seed_everything(seed: int) -> None:
    """Seed numpy, random, and torch for reproducibility."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def load_config(config_path: Path, input_dir: Path, output_dir: Path) -> tuple[ExperimentConfig, ExperimentPaths]:
    """Read YAML config and resolve canonical IO directories."""

    config_data = _read_yaml(config_path)
    features = tuple(config_data.get("features", []))
    if not features:
        raise ValueError("Config must define at least one feature.")
    experiment_config = ExperimentConfig(
        seed=int(config_data.get("seed", 42)),
        train_filename=config_data["train_filename"],
        test_filename=config_data.get("test_filename", ""),
        preprocessed_train_filename=config_data.get("preprocessed_train_filename", "train_preprocessed.parquet"),
        preprocessed_test_filename=config_data.get("preprocessed_test_filename", "test_preprocessed.parquet"),
        model_filename=config_data.get("model_filename", "model.joblib"),
        predictions_filename=config_data.get("predictions_filename", "predictions.csv"),
        id_col=config_data["id_col"],
        target=config_data["target"],
        features=features,
        valid_size=float(config_data.get("valid_size", 0.2)),
        n_estimators=int(config_data.get("n_estimators", 100)),
        model_type=config_data.get("model_type", "sklearn_hist_gb"),
        cv_folds=int(config_data.get("cv_folds", 1)),
        cv_shuffle=bool(config_data.get("cv_shuffle", False)),
        model_params=dict(config_data.get("model_params", {})),
    )
    paths = ExperimentPaths(input_dir=Path(input_dir), output_dir=Path(output_dir))
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    return experiment_config, paths


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text) or {}
    else:
        data = _simple_yaml_load(text)
    if not isinstance(data, dict):
        raise TypeError(f"Config file {path} must define a mapping at the top level.")
    return data


def _simple_yaml_load(text: str) -> dict[str, Any]:
    """
    Parses a tiny subset of YAML (key/value mappings plus nested dicts/lists).
    This keeps configs usable even when PyYAML is unavailable on the host.
    """

    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        lines.append((indent, stripped))

    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    idx = 0
    while idx < len(lines):
        indent, content = lines[idx]
        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()
        container = stack[-1][1]

        if content.startswith("- "):
            if not isinstance(container, list):
                raise ValueError("Encountered list item without a list container.")
            value = _parse_scalar(content[2:].strip())
            container.append(value)
            idx += 1
            continue

        if ":" not in content:
            raise ValueError(f"Malformed line: {content}")
        key, remainder = content.split(":", 1)
        key = key.strip()
        remainder = remainder.strip()

        if remainder:
            container[key] = _parse_scalar(remainder)
            idx += 1
            continue

        # Nested structure
        next_indent = lines[idx + 1][0] if idx + 1 < len(lines) else indent + 2
        next_content = lines[idx + 1][1] if idx + 1 < len(lines) else ""
        if next_indent <= indent:
            container[key] = {}
            idx += 1
            continue

        if next_content.startswith("- "):
            new_value: Any = []
        else:
            new_value = {}
        container[key] = new_value
        stack.append((next_indent, new_value))
        idx += 1

    return root


def _parse_scalar(token: str) -> Any:
    lowered = token.lower()
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    if lowered in {"null", "none", "~"}:
        return None
    if token.startswith(("'", '"')) and token.endswith(("'", '"')):
        return token[1:-1]
    try:
        if "." in token:
            return float(token)
        return int(token)
    except ValueError:
        return token


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to config.yaml.")
    parser.add_argument("-i", "--input-dir", required=True, help="Directory containing raw input data.")
    parser.add_argument("-o", "--output-dir", required=True, help="Directory where processed data/model artifacts live.")
    return parser.parse_args()
