"""Generate ML Ready Assets."""

import os

import dagster as dg
import mlflow
import pandas as pd

from challenge.defs.utils.config import experiment
from challenge.defs.utils.transformation_helper import (
    fit_transform_features,
    transform_features,
)

def generate_ml_ready_assets(experiment_cfg: dict):
    """Generate ML Ready Assets."""
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow.set_experiment("Data Preparation")
    mlflow.autolog()
    
    assets = []

    for experiment_name, exp_cfg in experiment_cfg.items():
        features = exp_cfg["features"]
        targets = exp_cfg["targets"]
        model_type = exp_cfg["model"]
        feature_set_name = exp_cfg["feature_set"]

        @dg.asset(
            name=f"{experiment_name}_ml_ready_dataset",
            group_name="model_train_eval",
            ins={
                "train_df": dg.AssetIn("train_df"),
                "test_df": dg.AssetIn("test_df"),
            },
            io_manager_key="lakefs_io_manager",
            metadata={"lakefs_branch": experiment_name},
        )
        def ml_ready_dataset(
            context: dg.AssetExecutionContext,
            train_df: pd.DataFrame,
            test_df: pd.DataFrame,
            *,
            _features=features,
            _targets=targets,
            _experiment_name=experiment_name,
            _model_type=model_type,
            _feature_set_name=feature_set_name,
            _exp_cfg=exp_cfg,
        ):
            # -------------------------
            # Feature selection
            # -------------------------

            X_train = train_df[_features].copy()
            y_train = train_df[_targets].copy()

            X_test = test_df[_features].copy()
            y_test = test_df[_targets].copy()

            # -------------------------
            # Train preprocessing
            # -------------------------

            X_train_processed, transformer = fit_transform_features(
                X_train,
                _exp_cfg.get(
                    "transformation",
                    {},
                ),
            )

            # -------------------------
            # Test preprocessing
            # -------------------------

            X_test_processed = transform_features(
                X_test,
                transformer,
            )

            result = {
                "X_train": X_train_processed,
                "y_train": y_train,
                "X_test": X_test_processed,
                "y_test": y_test,
                "feature_names": list(X_train_processed.columns),
            }

            context.add_output_metadata(
                {
                    "experiment": _experiment_name,
                    "model_type": _model_type,
                    "feature_set": _feature_set_name,
                    "targets": ", ".join(_targets),
                    "n_features": len(_features),
                    "train_rows": len(X_train_processed),
                    "test_rows": len(X_test_processed),
                    "features": ", ".join(_features),
                }
            )

            with mlflow.start_run(run_name=f"{_experiment_name}_data_prep"):
                mlflow.log_params(
                    {
                        "experiment": _experiment_name,
                        "model_type": _model_type,
                        "feature_set": _feature_set_name,
                        "n_features": len(_features),
                    }
                )

                run = mlflow.active_run()
                if run:
                    context.add_output_metadata(
                        {
                            "mlflow_run_id": run.info.run_id,
                            "feature_names": result["feature_names"],
                        }
                    )
                    result["_mlflow_run_id"] = run.info.run_id

            return result

        assets.append(ml_ready_dataset)

    return assets


ML_READY_ASSETS = generate_ml_ready_assets(experiment)
