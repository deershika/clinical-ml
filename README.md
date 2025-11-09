## Clinical ML experiments

This workspace exposes a small but reproducible pipeline for running tidy-data experiments (see `experiments/exp001`). Each stage is a separate script so you can swap datasets or models without touching shared glue code.

### Workflow

1. **Preprocess** raw parquet files into clean artifacts.
   ```bash
   python experiments/exp001/preprocessor.py \
     --config experiments/exp001/config.yaml \
     -i input \
     -o output/exp001
   ```
2. **Train** a scikit-learn gradient boosting model using the processed train parquet.
   ```bash
   python experiments/exp001/train.py \
     --config experiments/exp001/config.yaml \
     -i input \
     -o output/exp001
   ```
3. **Predict** on the processed test parquet once a model exists.
   ```bash
   python experiments/exp001/predict.py \
     --config experiments/exp001/config.yaml \
     -i input \
     -o output/exp001
   ```

The YAML configuration file specifies file names, column selections, and gradient boosting hyper-parameters, so you only edit one place to change experiments.

#### Model configuration

- `model_type`: choose `sklearn_hist_gb` (default), `lightgbm`, or `catboost` to plug in different estimators (external libraries are imported lazily).
- `model_params`: passed directly to the estimator constructor.
- `cv_folds`: set greater than 1 to enable K-fold cross-validation; the best model (lowest RMSE) is persisted, and `metrics.json` includes fold RMSE plus mean/std summaries.
- `cv_shuffle`: toggle shuffling before CV splits.

### Testing

Run the unit suite to ensure preprocessing/train/predict stay wired together:

```bash
python -m unittest discover
```
