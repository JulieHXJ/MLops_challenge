"""Generate model assets."""

import os

import dagster as dg
import mlflow
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from challenge.defs.utils.config import experiment
from challenge.defs.utils.model_eval_helper import cross_validate_multioutput_model
from challenge.defs.utils.transformation_helper import fit_transform_features
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Ridge
from catboost import CatBoostRegressor
from challenge.defs.utils.config import models_list, different_dataset

mlflow.set_tracking_uri(
    os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
)
mlflow.set_experiment("Model Training and Evaluation")
mlflow.autolog()


MODEL_REGISTRY = {}

for model_name in models_list:
    for dataset_name in different_dataset:
        if "xgboost" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = XGBRegressor
        elif "random_forest" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = RandomForestRegressor
        elif "ridge" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = Ridge
        elif "elastic_net" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = ElasticNet
        elif "extra_trees" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = ExtraTreesRegressor
        elif "catboost" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = CatBoostRegressor
        elif "linear_regression" in model_name:
            MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = LinearRegression


# MODEL_REGISTRY = {
#     "multiout_xgboost": XGBRegressor,
#     "multiout_random_forest": RandomForestRegressor,
#     "multiout_ridge": Ridge,
#     "multiout_elastic_net": ElasticNet,
#     "multiout_extra_trees": ExtraTreesRegressor,
#     "multiout_catboost": CatBoostRegressor,
#     "catboost_numeric_baseline": CatBoostRegressor,
#     "catboost_graph_only": CatBoostRegressor,
#     "catboost_all_engineered": CatBoostRegressor,
#     "elastic_net_numeric_baseline": ElasticNet,
#     "elastic_net_graph_only": ElasticNet,
#     "elastic_net_all_engineered": ElasticNet,
#     "ridge_numeric_baseline": Ridge,
#     "ridge_graph_only": Ridge,
#     "ridge_all_engineered": Ridge,
#     "extra_trees_numeric_baseline": ExtraTreesRegressor,
#     "extra_trees_graph_only": ExtraTreesRegressor,
#     "extra_trees_all_engineered": ExtraTreesRegressor,
#     "random_forest_numeric_baseline": RandomForestRegressor,
#     "random_forest_graph_only": RandomForestRegressor,
#     "random_forest_all_engineered": RandomForestRegressor,
#     "xgboost_numeric_baseline": XGBRegressor,
#     "xgboost_graph_only": XGBRegressor,
#     "xgboost_all_engineered": XGBRegressor,
#     "linear_regression_numeric_baseline": LinearRegression,
#     "linear_regression_graph_only": LinearRegression,
#     "linear_regression_all_engineered": LinearRegression,
# }

NON_ESTIMATOR_PARAMS = {
    "scaler_name",
    "multioutput_wrapper",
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
                
                # Explicitly log the model as an MLflow artifact (autolog sometimes skips wrappers)
                mlflow.sklearn.log_model(model, "model")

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

    return assets


MODEL_ASSETS = create_model_assets(experiment)
