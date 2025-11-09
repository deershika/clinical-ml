"""
file: experiments/exp001/train.py
role: trains a scikit-learn gradient boosting model on the processed parquet artifacts.
why: keeps model-building logic transparent and reproducible.
"""
from __future__ import annotations
import json
import sys
import importlib.util
from pathlib import Path
import pandas as pd
import numpy as np
from joblib import dump
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, train_test_split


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


def _build_estimator(config):
    model_type = config.model_type.lower()

    if model_type == "sklearn_hist_gb":
        return HistGradientBoostingRegressor(
            max_iter=config.n_estimators,
            random_state=config.seed,
            **config.model_params,
        )
    if model_type == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError("LightGBM is not installed; install lightgbm to use model_type 'lightgbm'.") from exc

        return lgb.LGBMRegressor(
            n_estimators=config.n_estimators,
            random_state=config.seed,
            **config.model_params,
        )
    if model_type == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:  # pragma: no cover
            raise ImportError("CatBoost is not installed; install catboost to use model_type 'catboost'.") from exc

        params = {"iterations": config.n_estimators, "random_seed": config.seed, "verbose": False}
        params.update(config.model_params)
        return CatBoostRegressor(**params)

    raise ValueError(f"Unsupported model_type '{config.model_type}'.")


def _evaluate_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _cross_validate_model(config, X, y):
    folds = max(1, config.cv_folds)
    if folds <= 1:
        return None
    kf = KFold(
        n_splits=folds,
        shuffle=config.cv_shuffle,
        random_state=config.seed if config.cv_shuffle else None,
    )
    scores = []
    models = []
    for train_idx, valid_idx in kf.split(X):
        estimator = _build_estimator(config)
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = estimator.predict(X.iloc[valid_idx])
        scores.append(_evaluate_rmse(y.iloc[valid_idx], preds))
        models.append(estimator)
    best_idx = int(np.argmin(scores))
    return {"models": models, "scores": scores, "best_model": models[best_idx]}


def run_training(config_path: Path, input_dir: Path, output_dir: Path) -> Path:
    config, paths = mlu.load_config(config_path, input_dir, output_dir)
    mlu.seed_everything(config.seed)

    train_path = paths.output_dir / config.preprocessed_train_filename
    if not train_path.exists():
        raise FileNotFoundError(f"Missing preprocessed train file: {train_path}. Run preprocessor first.")

    df = pd.read_parquet(train_path)
    feature_columns = list(config.features)
    X = df[feature_columns]
    y = df[config.target]
    if config.cv_folds and config.cv_folds > 1:
        cv_result = _cross_validate_model(config, X, y)
        model = cv_result["best_model"]
        fold_scores = cv_result["scores"]
        metrics = {
            "fold_rmse": fold_scores,
            "mean_rmse": float(np.mean(fold_scores)),
            "std_rmse": float(np.std(fold_scores)),
            "cv_folds": config.cv_folds,
        }
    else:
        X_train, X_valid, y_train, y_valid = train_test_split(
            X,
            y,
            test_size=config.valid_size,
            random_state=config.seed,
        )
        model = _build_estimator(config)
        model.fit(X_train, y_train.to_numpy().ravel())
        preds = model.predict(X_valid)
        rmse = _evaluate_rmse(y_valid, preds)
        metrics = {"rmse": rmse, "valid_size": config.valid_size}

    model_path = paths.output_dir / config.model_filename
    dump(model, model_path)

    metrics_path = paths.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model_path


def main() -> None:
    args = mlu.parse_args("Train gradient boosting model for exp001.")
    run_training(Path(args.config), Path(args.input_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
