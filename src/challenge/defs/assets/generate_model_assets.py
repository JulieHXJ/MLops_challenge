"""Generate model assets."""

import os

import dagster as dg
import mlflow
import os

import dagster as dg
import mlflow

from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

from challenge.defs.utils.config import experiment
from challenge.defs.utils.model_eval_helper import cross_validate_multioutput_model, build_estimator
from sklearn.ensemble import RandomForestRegressor
from challenge.defs.utils.transformation_helper import fit_transform_features
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Ridge
from challenge.defs.utils.config import models_list, different_dataset

MODEL_REGISTRY = {
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "elastic_net": ElasticNet,
    "extra_trees": ExtraTreesRegressor,
    "random_forest": RandomForestRegressor,
    "xgboost": XGBRegressor,
}

if CatBoostRegressor is not None:
    MODEL_REGISTRY["catboost"] = CatBoostRegressor

# MODEL_REGISTRY = {}

# for model_name in models_list:
#     for dataset_name in different_dataset:
#         if "xgboost" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = XGBRegressor
#         elif "random_forest" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = RandomForestRegressor
#         elif "ridge" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = Ridge
#         elif "elastic_net" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = ElasticNet
#         elif "extra_trees" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = ExtraTreesRegressor
#         elif "catboost" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = CatBoostRegressor
#         elif "linear_regression" in model_name:
#             MODEL_REGISTRY[f"{model_name}_{dataset_name}"] = LinearRegression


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




def create_model_assets(
    experiment_cfg: dict,
):
    """Create Model Assets."""

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow.set_experiment("Model Training and Evaluation")
    mlflow.autolog()

    assets = []

    for experiment_name, model_cfg in experiment_cfg.items():
        model_type = model_cfg["model"]

        if model_type not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available models: {list(MODEL_REGISTRY.keys())}"
            )

        estimator_cls = MODEL_REGISTRY[model_type]

        @dg.asset(
            name=f"{experiment_name}_model",
            group_name="model_train_eval",
            ins={
                "ml_ready_dataset": dg.AssetIn(
                    f"{experiment_name}_ml_ready_dataset",
                    metadata={"lakefs_branch": experiment_name},
                )
            },
            io_manager_key="lakefs_io_manager",
            metadata={"lakefs_branch": experiment_name},
        )
        def train_model(
            context: dg.AssetExecutionContext,
            ml_ready_dataset,
            *,
            _experiment_name=experiment_name,
            _model_type=model_type,
            _model_cfg=model_cfg.copy(),
            _estimator_cls=estimator_cls,
        ):

            # ── Unpack (new keys from ml_ready_dataset) ─────────────────
            X_raw = ml_ready_dataset["X_raw"]
            y = ml_ready_dataset["y"]

            with mlflow.start_run(run_name=f"{_experiment_name}_training"):
                mlflow.set_tag("run_role", "model_training_parent")
                mlflow.set_tag("lakefs_branch", _experiment_name)
                mlflow.set_tag("model_type", _model_type)
                mlflow.set_tag("feature_set", _model_cfg["feature_set"])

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
                        mlflow.set_tag("run_role", "cv_fold")
                        mlflow.log_metrics({f"val_{k}": v for k, v in fm.items()})

                # Log aggregated CV metrics to parent run
                mlflow.log_metrics(cv_metrics)

                # ── 2. Final model: fit transformer + model on ALL data ──────
                X_processed, transformer = fit_transform_features(
                    X_raw,
                    _model_cfg.get("transformation", {}),
                )

                model = build_estimator(_estimator_cls, _model_cfg["params"])
                model.fit(X_processed, y)

                mlflow.log_dict(_model_cfg, "experiment_config.json")

                result = {
                    "model": model,
                    "transformer": transformer,
                    "cv_metrics": cv_metrics,
                    "fold_metrics": fold_metrics,
                    "feature_names": list(X_processed.columns),
                    "target_names": list(y.columns),
                    "experiment": _experiment_name,
                    "model_type": _model_type,
                    "feature_set": _model_cfg["feature_set"],
                    "model_cfg": _model_cfg,
                }

                run = mlflow.active_run()
                if run:
                    context.add_output_metadata(
                        {
                            "mlflow_run_id": run.info.run_id,
                            "experiment": _experiment_name,
                            "model_type": _model_type,
                            "feature_set": _model_cfg["feature_set"],
                        }
                    )

            return result

        assets.append(train_model)

    return assets


MODEL_ASSETS = create_model_assets(experiment)
