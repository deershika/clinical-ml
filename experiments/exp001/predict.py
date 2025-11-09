"""
file: experiments/exp001/predict.py
role: loads the trained scikit-learn model and produces CSV predictions.
why: keeps inference deterministic and scriptable from exec.sh.
"""
from __future__ import annotations

from pathlib import Path
import sys
import importlib.util
import numpy as np
import pandas as pd
from joblib import load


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


def run_prediction(config: mlu.ExperimentConfig, paths: mlu.ExperimentPaths) -> Path:
    model_path = paths.output_dir / config.model_filename
    test_path = paths.output_dir / config.preprocessed_test_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Preprocessed test data not found: {test_path}. Run preprocessor first.")

    feature_frame = pd.read_parquet(test_path)
    feature_columns = list(config.features)
    if not set(feature_columns).issubset(feature_frame.columns):
        missing = sorted(set(feature_columns) - set(feature_frame.columns))
        raise ValueError(f"Missing prediction features: {missing}")

    model = load(model_path)
    preds = model.predict(feature_frame[feature_columns])
    predictions_path = paths.output_dir / config.predictions_filename
    prediction_df = _build_prediction_frame(feature_frame, preds, config.id_col)
    prediction_df.to_csv(predictions_path, index=False)
    return predictions_path


def _build_prediction_frame(feature_frame: pd.DataFrame, preds, id_col: str) -> pd.DataFrame:
    preds_array = np.array(preds)
    output = pd.DataFrame()
    if id_col in feature_frame.columns:
        output[id_col] = feature_frame[id_col]
    else:
        output["row_id"] = range(len(feature_frame))

    if preds_array.ndim == 1:
        output["prediction"] = preds_array
    else:
        for idx in range(preds_array.shape[1]):
            output[f"class_{idx}"] = preds_array[:, idx]
    return output


def main() -> None:
    args = mlu.parse_args("Run inference for exp001.")
    config, paths = mlu.load_config(Path(args.config), Path(args.input_dir), Path(args.output_dir))
    run_prediction(config, paths)


if __name__ == "__main__":
    main()
