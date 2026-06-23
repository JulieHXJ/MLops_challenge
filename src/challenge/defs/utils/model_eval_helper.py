"""module provides helper functions for model evaluation."""

import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import numpy as np
from challenge.defs.utils.transformation_helper import fit_transform_features, transform_features

from sklearn.multioutput import MultiOutputRegressor



NON_ESTIMATOR_PARAMS = {
    "scaler_name",
    "multioutput_wrapper",
}

def build_estimator(estimator_cls, estimator_params: dict):
    """Build estimator safely by removing non-estimator config params."""
    params = estimator_params.copy()

    use_multioutput_wrapper = params.pop("multioutput_wrapper", False)

    for param in NON_ESTIMATOR_PARAMS:
        params.pop(param, None)

    base_estimator = estimator_cls(**params)

    if use_multioutput_wrapper:
        return MultiOutputRegressor(base_estimator)

    return base_estimator

def evaluate_multioutput_model(
    y_true: pd.DataFrame,
    y_pred,
    *,
    target_scales: dict[str, float] | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Evaluate multi-output predictions target by target.

    Returns keys like:
    - rmse
    - mae
    - r2
    - nrmse
    """
    if not isinstance(y_true, pd.DataFrame):
        raise TypeError("y_true must be a pandas DataFrame with target columns.")

    target_names = list(y_true.columns)

    y_pred_df = pd.DataFrame(
        y_pred,
        columns=target_names,
        index=y_true.index,
    )

    metrics = {}

    for target in target_names:
        yt = y_true[target].to_numpy()
        yp = y_pred_df[target].to_numpy()

        valid_mask = np.isfinite(yt) & np.isfinite(yp)

        if valid_mask.sum() == 0:
            metrics[f"rmse_{target}"] = np.nan
            metrics[f"mae_{target}"] = np.nan
            metrics[f"r2_{target}"] = np.nan
            metrics[f"nrmse_{target}"] = np.nan
            continue

        yt_valid = yt[valid_mask]
        yp_valid = yp[valid_mask]

        rmse = root_mean_squared_error(yt_valid, yp_valid)
        mae = mean_absolute_error(yt_valid, yp_valid)

        if np.std(yt_valid, ddof=0) <= eps:
            r2 = np.nan
        else:
            r2 = r2_score(yt_valid, yp_valid)

        if target_scales is not None:
            scale = target_scales.get(target, np.nan)
        else:
            scale = np.std(yt_valid, ddof=0)

        nrmse = rmse / scale if scale and scale > eps else np.nan

        metrics[f"rmse_{target}"] = float(rmse)
        metrics[f"mae_{target}"] = float(mae)
        metrics[f"r2_{target}"] = float(r2) if np.isfinite(r2) else np.nan
        metrics[f"nrmse_{target}"] = float(nrmse) if np.isfinite(nrmse) else np.nan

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
    """Cross-validate a multi-output model.

    Important:
    - Feature transformers are fitted only on each fold's training rows.
    - Validation rows are transformed using the fold-fitted transformer.
    - Aggregated metrics include mean and std across folds.
    """
    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    fold_metrics = []

    # Use full target scale only for metric normalization.
    target_scales = y.std(ddof=0).replace(0, np.nan).to_dict()

    for train_idx, val_idx in kf.split(X_raw):
        X_fold_train_raw = X_raw.iloc[train_idx].copy()
        X_fold_val_raw = X_raw.iloc[val_idx].copy()

        y_fold_train = y.iloc[train_idx].copy()
        y_fold_val = y.iloc[val_idx].copy()

        # Fit transformer only on fold training rows — avoids leakage.
        X_fold_train, transformer = fit_transform_features(
            X_fold_train_raw,
            model_cfg.get("transformation", {}),
        )

        # Transform validation rows using the fold-fitted transformer.
        X_fold_val = transform_features(
            X_fold_val_raw,
            transformer,
        )

        fold_model = build_estimator(
            estimator_cls,
            estimator_params,
        )

        fold_model.fit(X_fold_train, y_fold_train)

        y_pred_val = fold_model.predict(X_fold_val)

        fold_metrics.append(
            evaluate_multioutput_model(
                y_fold_val,
                y_pred_val,
                target_scales=target_scales,
            )
        )

    all_keys = fold_metrics[0].keys()
    aggregated = {}

    for key in all_keys:
        values = np.array(
            [fm.get(key, np.nan) for fm in fold_metrics],
            dtype=float,
        )

        valid_values = values[np.isfinite(values)]

        if len(valid_values) == 0:
            aggregated[f"cv_{key}_mean"] = np.nan
            aggregated[f"cv_{key}_std"] = np.nan
        else:
            aggregated[f"cv_{key}_mean"] = float(np.mean(valid_values))
            aggregated[f"cv_{key}_std"] = float(np.std(valid_values, ddof=0))

    return aggregated, fold_metrics