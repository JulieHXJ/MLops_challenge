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

mlflow.autolog()

def generate_ml_ready_assets(experiment_cfg: dict):
    """Generate ML-ready datasets for each experiment."""
    assets = []

    for experiment_name, exp_cfg in experiment_cfg.items():
        features = exp_cfg["features"]
        targets = exp_cfg["targets"]

        @dg.asset(
            name=f"{experiment_name}_ml_ready_dataset",
            group_name="selected_feature_dataset",
            ins={
                "added_graph_features": dg.AssetIn("added_graph_features"),
            },
            io_manager_key="lakefs_io_manager",
            metadata={"lakefs_branch": experiment_name},
        )
        def ml_ready_dataset(
            context: dg.AssetExecutionContext,
            added_graph_features: pd.DataFrame,
            *,
            _features=features,
            _targets=targets,
            _experiment_name=experiment_name,
            _exp_cfg=exp_cfg.copy(),
        ):
            X_raw = added_graph_features[_features].copy()
            y = added_graph_features[_targets].copy()

            context.add_output_metadata(
                {
                    "experiment": _experiment_name,
                    "model": _exp_cfg["model"],
                    "feature_set": _exp_cfg["feature_set"],
                    "targets": list(_targets),
                    "n_targets": len(_targets),
                    "n_features": len(_features),
                    "total_rows": len(X_raw),
                    "features": ", ".join(_features),
                }
            )

            result = {
                "X_raw": X_raw,
                "y": y,
                "feature_names": list(X_raw.columns),
                "target_names": list(y.columns),
                "model_cfg": _exp_cfg,
            }

            with mlflow.start_run(run_name=f"{_experiment_name}_data_prep"):
                mlflow.log_params(
                    {
                        "experiment": _experiment_name,
                        "model_type": _exp_cfg["model"],
                        "feature_set": _exp_cfg["feature_set"],
                        "n_features": len(_features),
                        "n_targets": len(_targets),
                    }
                )

                run = mlflow.active_run()
                if run:
                    context.add_output_metadata(
                        {
                            "mlflow_run_id": run.info.run_id,
                            "feature_names": result["feature_names"],
                            "target_names": result["target_names"],
                        }
                    )
                    result["_mlflow_run_id"] = run.info.run_id

            return result

        assets.append(ml_ready_dataset)

    return assets



ML_READY_ASSETS = generate_ml_ready_assets(experiment)
