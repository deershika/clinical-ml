"""
file: experiments/exp001/preprocessor.py
role: turns raw tidy data into clean parquet files consumed by training/prediction.
why: isolates imputations so they are reproducible and testable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import sys
import importlib.util
import pandas as pd


def _load_mlpy_util():
    module_name = "mlpy_util"
    module_path = Path(__file__).resolve().parent / "modules" / "mlpy" / "util.py"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load mlpy util from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


mlu = _load_mlpy_util()
ExperimentConfig = mlu.ExperimentConfig


def run_preprocessing(config_path: Path, input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Entry point that other modules and tests can call directly."""

    config, paths = mlu.load_config(config_path, input_dir, output_dir)
    train_df = _load_frame(paths.input_dir / config.train_filename, expected_cols=config.features + (config.target,))
    if config.test_filename:
        test_df = _load_frame(paths.input_dir / config.test_filename, expected_cols=config.features, allow_missing=True)
    else:
        test_df = pd.DataFrame(columns=list(config.features))

    processed_train = _prepare_frame(train_df, config, include_target=True)
    processed_test = _prepare_frame(test_df, config, include_target=False)

    train_path = paths.output_dir / config.preprocessed_train_filename
    test_path = paths.output_dir / config.preprocessed_test_filename
    processed_train.to_parquet(train_path, index=False)
    if not processed_test.empty:
        processed_test.to_parquet(test_path, index=False)
    return train_path, test_path


def _load_frame(path: Path, expected_cols: Iterable[str], allow_missing: bool = False) -> pd.DataFrame:
    if not path.exists():
        if allow_missing:
            return pd.DataFrame(columns=list(expected_cols))
        raise FileNotFoundError(f"Required data file not found: {path}")
    df = pd.read_parquet(path)
    missing = [col for col in expected_cols if col not in df.columns]
    if missing and not allow_missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    return df


def _prepare_frame(df: pd.DataFrame, config: ExperimentConfig, include_target: bool) -> pd.DataFrame:
    keep_columns: list[str] = list(config.features)
    if include_target:
        keep_columns.append(config.target)
    if config.id_col and config.id_col not in keep_columns and config.id_col in df.columns:
        keep_columns.append(config.id_col)
    existing = [col for col in keep_columns if col in df.columns]
    if not existing:
        return pd.DataFrame(columns=keep_columns)
    result = df[existing].copy()
    _impute_inplace(result)
    return result.reset_index(drop=True)


def _impute_inplace(df: pd.DataFrame) -> None:
    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns
    categorical_cols = [col for col in df.columns if col not in numeric_cols]
    for col in numeric_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)
    for col in categorical_cols:
        if df[col].isna().all():
            df[col] = df[col].fillna("missing")
        else:
            df[col] = df[col].fillna(df[col].mode(dropna=True).iloc[0])


def main() -> None:
    args = mlu.parse_args("Preprocess raw clinical tables for exp001.")
    run_preprocessing(Path(args.config), Path(args.input_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
