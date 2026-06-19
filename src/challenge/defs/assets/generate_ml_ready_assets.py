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

mlflow.set_tracking_uri(
    os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
)
mlflow.set_experiment("Data Preparation")
mlflow.autolog()


def generate_ml_ready_assets(experiment_cfg: dict):
    """Generate ML Ready Assets."""
    assets = []

    for model_name, model_cfg in experiment_cfg.items():
        features = model_cfg["features"]
        target = model_cfg["targets"]

        @dg.asset(
            name=f"{model_name}_ml_ready_dataset",
            group_name="model_train_eval",
            ins={
                "added_graph_features": dg.AssetIn("added_graph_features"),
            },
            io_manager_key="lakefs_io_manager",
            metadata={"lakefs_branch": model_name},
        )
        def ml_ready_dataset(
            context: dg.AssetExecutionContext,
            added_graph_features: pd.DataFrame,
            *,
            _features=features,
            _target=target,
            _model_name=model_name,
            _model_cfg=model_cfg,
        ):
            # -------------------------
            # Feature & target selection
            # No fit_transform here — done per fold in train_model to avoid leakage
            # -------------------------
            X_raw = added_graph_features[_features].copy()
            y = added_graph_features[_target].copy()

            context.add_output_metadata(
                {
                    "model": _model_name,
                    "target": _target,
                    "n_features": len(_features),
                    "total_rows": len(X_raw),
                    "features": ", ".join(_features),
                }
            )

            result = {
                "X_raw": X_raw,  # raw, unprocessed — CV loop will fit_transform per fold
                "y": y,
                "feature_names": list(X_raw.columns),
                "model_cfg": _model_cfg,  # pass cfg so train_model can access transformation config per fold
            }

            with mlflow.start_run(run_name=f"{_model_name}_data_prep"):
                mlflow.log_params(
                    {"model_name": _model_name, "n_features": len(_features)}
                )

                run = mlflow.active_run()
                if run:
                    context.add_output_metadata(
                        {
                            "mlflow_run_id": run.info.run_id,
                            "feature_names": result.get("feature_names", []),
                        }
                    )
                    result["_mlflow_run_id"] = run.info.run_id

            return result

        assets.append(ml_ready_dataset)

    return assets


ML_READY_ASSETS = generate_ml_ready_assets(experiment)
