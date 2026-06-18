import json
import os
import pandas as pd
import tempfile
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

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


def log_feature_metadata(
    feature_columns: list[str],
    target_columns: list[str],
) -> None:
    """Log feature and target column metadata to MLflow."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(feature_columns, f, indent=2)
        feature_path = f.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(target_columns, f, indent=2)
        target_path = f.name

    mlflow.log_artifact(feature_path, artifact_path="metadata")
    mlflow.log_artifact(target_path, artifact_path="metadata")

    os.remove(feature_path)
    os.remove(target_path)