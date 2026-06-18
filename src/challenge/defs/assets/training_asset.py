"""Training asset module."""

import os

import dagster as dg
import mlflow
import pandas as pd

from challenge.defs.utils.config import DELETED_COLS, FEATURES, TARGETS, params
from challenge.model_factory import ModelFactory, Trainer

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.set_experiment("Model Training and Evaluation")

mlflow.autolog()


@dg.asset(group_name="model_train_eval")
def train_and_score_all_models(
    context: dg.AssetExecutionContext,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Train and score all models on the given data."""
    features = [
        col
        for col in FEATURES
        if col not in DELETED_COLS and col not in TARGETS
    ]

    X_train, y_train = (
        train_df[features],
        train_df[TARGETS],
    )
    X_test, y_test = (
        test_df[features],
        test_df[TARGETS],
    )

    best = {
        "run_id": None,
        "artifact_path": None,
        "r2": float("-inf"),
        "model_type": None,
    }
    all_scores = {}

    for model_name in ModelFactory.REGISTRY:
        current_params = dict(params.get(model_name, {}))
        scaler_name = current_params.pop("scaler_name", "standard")
        model = ModelFactory.create(
            model_name=model_name,
            params=current_params,
            scaler_name=scaler_name,
        )
        trainer = Trainer(model)

        with mlflow.start_run(run_name=f"train_{model_name}") as run:
            artifact_path = model.__class__.__name__
            current_params["model_name"] = artifact_path

            trainer.fit(X_train, y_train)
            metrics = trainer.evaluate(X_test, y_test)

            r2 = float(metrics.get("r2", float("-inf")))
            all_scores[model_name] = metrics

            if r2 > best["r2"]:
                best = {
                    "run_id": run.info.run_id,
                    "artifact_path": artifact_path,
                    "r2": r2,
                    "model_type": model_name,
                }

    metadata = {
        **best,
        "all_model_scores": dg.MetadataValue.json(all_scores),
        "features": features,
        "targets": TARGETS,
        "deleted_cols": DELETED_COLS,
    }
    context.add_output_metadata(metadata)
    return X_train
