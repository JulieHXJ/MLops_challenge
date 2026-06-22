"""Generate model assets."""

import os

import dagster as dg
import mlflow
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from challenge.defs.utils.config import experiment
from challenge.defs.utils.model_eval_helper import cross_validate_multioutput_model
from challenge.defs.utils.transformation_helper import fit_transform_features

mlflow.set_tracking_uri(
    os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
)
mlflow.set_experiment("Model Training and Evaluation")
mlflow.autolog()


MODEL_REGISTRY = {
    "multiout_xgboost": XGBRegressor,
    "multiout_random_forest": RandomForestRegressor,
}


def create_model_assets(
    experiment_cfg: dict,
):
    """Create Model Assets."""
    assets = []

    for model_name, model_cfg in experiment_cfg.items():
        estimator_cls = MODEL_REGISTRY[model_name]

        @dg.asset(
            name=f"{model_name}_model",
            group_name="model_train_eval",
            ins={
                "ml_ready_dataset": dg.AssetIn(
                    f"{model_name}_ml_ready_dataset",
                    metadata={"lakefs_branch": model_name},
                )
            },
            io_manager_key="lakefs_io_manager",
            metadata={"lakefs_branch": model_name},
        )
        def train_model(
            context: dg.AssetExecutionContext,
            ml_ready_dataset,
            *,
            _model_name=model_name,
            _model_cfg=model_cfg,
            _estimator_cls=estimator_cls,
        ):

            # ── Unpack (new keys from ml_ready_dataset) ─────────────────
            X_raw = ml_ready_dataset["X_raw"]
            y = ml_ready_dataset["y"]

            with mlflow.start_run(run_name=f"{_model_name}_training"):

                # ── 1. 5-fold CV on raw data (fit_transform inside each fold) ──
                cv_metrics, fold_metrics = cross_validate_multioutput_model(
                    estimator_cls=_estimator_cls,
                    estimator_params=_model_cfg["params"],
                    model_cfg=_model_cfg,
                    X_raw=X_raw,
                    y=y,
                )

                # Log per-fold metrics as nested runs
                for fold_idx, fm in enumerate(fold_metrics):
                    with mlflow.start_run(run_name=f"fold_{fold_idx + 1}", nested=True):
                        mlflow.log_metrics({f"val_{k}": v for k, v in fm.items()})

                # Log aggregated CV metrics to parent run
                mlflow.log_metrics(cv_metrics)

                # ── 2. Final model: fit transformer + model on ALL data ──────
                X_processed, _ = fit_transform_features(
                    X_raw, _model_cfg.get("transformation", {})
                )
                model = _estimator_cls(**_model_cfg["params"])

                model.fit(X_processed, y)

                mlflow.log_dict(_model_cfg, "experiment_config.json")

                result = {
                    "model": model,
                    "cv_metrics": cv_metrics,
                    "fold_metrics": fold_metrics,
                    "feature_names": list(X_processed.columns),
                }

                run = mlflow.active_run()
                if run:
                    mlflow.set_tag("lakefs_branch", _model_name)
                    context.add_output_metadata({"mlflow_run_id": run.info.run_id})
                    result["_mlflow_run_id"] = run.info.run_id

            return result

        assets.append(train_model)

        @dg.asset(
            name=f"{model_name}_model_metrics",
            group_name="model_train_eval",
            ins={
                "model_result": dg.AssetIn(
                    f"{model_name}_model",
                    metadata={"lakefs_branch": model_name},
                )
            },
            io_manager_key="lakefs_io_manager",
            metadata={"lakefs_branch": model_name},
        )
        def model_metrics(context: dg.AssetExecutionContext, model_result):
            cv_metrics = model_result.get("cv_metrics", {})
            feature_names = model_result.get("feature_names", [])
            
            metadata = dict(cv_metrics)
            metadata["feature_names"] = dg.MetadataValue.json(feature_names)
            
            context.add_output_metadata(metadata)
            return {"cv_metrics": cv_metrics, "feature_names": feature_names}

        assets.append(model_metrics)

    return assets


MODEL_ASSETS = create_model_assets(experiment)
