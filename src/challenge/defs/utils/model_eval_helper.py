"""module provides helper functions for model evaluation."""

import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from challenge.defs.utils.transformation_helper import fit_transform_features, transform_features


def evaluate_multioutput_model(
    y_true: pd.DataFrame,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Evaluate a multi-output regression model."""
    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }

    target_mae = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    target_mse = mean_squared_error(y_true, y_pred, multioutput="raw_values")
    target_r2 = r2_score(y_true, y_pred, multioutput="raw_values")

    for i, target in enumerate(y_true.columns):
        metrics[f"mae_{target}"] = float(target_mae[i])
        metrics[f"rmse_{target}"] = float(np.sqrt(target_mse[i]))
        metrics[f"r2_{target}"] = float(target_r2[i])

    return metrics


def cross_validate_multioutput_model(
    estimator_cls,
    estimator_params: dict,
    model_cfg: dict,
    X_raw: pd.DataFrame,
    y: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, float], list[dict[str, float]]]:

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics = []

    for train_idx, val_idx in kf.split(X_raw):
        X_fold_train_raw = X_raw.iloc[train_idx]
        X_fold_val_raw   = X_raw.iloc[val_idx]

        # fit_transform only on fold train rows — no leakage
        X_fold_train, transformer = fit_transform_features(
            X_fold_train_raw, model_cfg.get("transformation", {})
        )
        X_fold_val = transform_features(X_fold_val_raw, transformer)

        fold_model = estimator_cls(**estimator_params)
        fold_model.fit(X_fold_train, y.iloc[train_idx])

        y_pred_val = fold_model.predict(X_fold_val)
        fold_metrics.append(evaluate_multioutput_model(y.iloc[val_idx], y_pred_val))

    all_keys = fold_metrics[0].keys()
    aggregated = {
        f"cv_{k}_mean": float(np.mean([fm[k] for fm in fold_metrics]))
        for k in all_keys
    } | {
        f"cv_{k}_std": float(np.std([fm[k] for fm in fold_metrics]))
        for k in all_keys
    }

    return aggregated, fold_metrics