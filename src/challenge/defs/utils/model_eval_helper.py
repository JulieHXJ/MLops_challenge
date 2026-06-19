"""module provides helper functions for model evaluation."""

import pandas as pd
import json
import os
import tempfile
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def regression_metrics(y_true, y_pred):
    """Regression Metrics."""
    result = {
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),
        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),
    }
    print(result)

    return result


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

    print(f"metrics: {metrics}")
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


#
# def prepare_multioutput_data(
#     train_df: pd.DataFrame,
#     test_df: pd.DataFrame,
#     targets: list[str],
#     non_feature_columns: list[str],
# ):
#     """Prepare feature and target matrices for multi-output regression."""
#     excluded = set(targets + non_feature_columns)
#
#     features = [
#         col
#         for col in train_df.columns
#         if col not in excluded
#         and pd.api.types.is_numeric_dtype(train_df[col])
#     ]
#
#     X_train = train_df[features]
#     y_train = train_df[targets]
#     X_test = test_df[features]
#     y_test = test_df[targets]
#
#     return X_train, y_train, X_test, y_test, features
#
#
# def train_evaluate_log_model(
#     model_name: str,
#     model_params: dict,
#     X_train: pd.DataFrame,
#     y_train: pd.DataFrame,
#     X_test: pd.DataFrame,
#     y_test: pd.DataFrame,
#     feature_columns: list[str],
#     target_columns: list[str],
#     registered_model_name: str,
#     max_rmse_to_register: float,
# ) -> dict:
#     """Train one model, evaluate it, and log results to MLflow."""
#     current_params = dict(model_params)
#     scaler_name = current_params.pop("scaler_name", None)
#
#     model = ModelFactory.create(
#         model_name=model_name,
#         params=current_params,
#         scaler_name=scaler_name,
#     )
#
#     trainer = Trainer(model)
#
#     with mlflow.start_run(run_name=f"multioutput_{model_name}") as run:
#         trainer.fit(X_train, y_train)
#         metrics = trainer.evaluate(X_test, y_test)
#
#         mlflow.log_param("model_type", model_name)
#         mlflow.log_param("scaler_name", scaler_name or "none")
#         mlflow.log_param("n_features", len(feature_columns))
#         mlflow.log_param("n_targets", len(target_columns))
#         mlflow.log_params(current_params)
#         mlflow.log_metrics(metrics)
#
#         log_feature_metadata(
#             feature_columns=feature_columns,
#             target_columns=target_columns,
#         )
#
#         mlflow.sklearn.log_model(
#             sk_model=trainer.model,
#             artifact_path="model",
#         )
#
#         registered_version = None
#
#         if metrics["rmse"] <= max_rmse_to_register:
#             registered_model = mlflow.register_model(
#                 model_uri=f"runs:/{run.info.run_id}/model",
#                 name=registered_model_name,
#             )
#             registered_version = registered_model.version
#
#         return {
#             "model_name": model_name,
#             "run_id": run.info.run_id,
#             "artifact_path": "model",
#             "registered_version": registered_version,
#             **metrics,
#         }