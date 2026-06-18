import json
import tempfile
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def evaluate_model(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


def log_single_run(
    model,
    model_type,
    target,
    feature_set_name,
    feature_columns,
    X_train,
    X_val,
    y_train,
    y_val,
):
    with mlflow.start_run() as run:
        model.fit(X_train[feature_columns], y_train[target])

        y_pred = model.predict(X_val[feature_columns])
        metrics = evaluate_model(y_val[target], y_pred)

        mlflow.log_param("target", target)
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("feature_set_name", feature_set_name)
        mlflow.log_param("n_features", len(feature_columns))

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(feature_columns, f, indent=2)
            feature_file_path = f.name

        mlflow.log_artifact(feature_file_path, artifact_path="metadata")

        return {
            "run_id": run.info.run_id,
            "target": target,
            "model_type": model_type,
            "feature_set_name": feature_set_name,
            "feature_columns": feature_columns,
            **metrics,
        }