"""Generate model assets."""

import os
import joblib

import dagster as dg
import mlflow

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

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
from challenge.defs.utils.config import experiment
from lakefs_spec import LakeFSFileSystem
from challenge.defs.utils.lakefs_helper import get_lakefs_config

mlflow.set_tracking_uri(
    os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
)
mlflow.set_experiment("Model Training and Evaluation")
mlflow.autolog()


MODEL_REGISTRY = {
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "ridge_strong": Ridge,
    "elastic_net": ElasticNet,
    "elastic_net_sparse": ElasticNet,
    "extra_trees": ExtraTreesRegressor,
    "random_forest": RandomForestRegressor,
    "random_forest_deep": RandomForestRegressor,
    "xgboost": XGBRegressor,          # wrapped in train_model if multioutput needed
    "xgboost_deep": XGBRegressor,
    "catboost": CatBoostRegressor,
    "catboost_bagging": CatBoostRegressor,
    "catboost_regularised": CatBoostRegressor,
}

def create_model_assets(
    experiment_cfg: dict,
):
    """Create Model Assets."""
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
            metadata={
                "lakefs_branch": experiment_name,
                "source_branch": "main"
            },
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


                # Adding split before Training
                X_train, X_val, y_train, y_val = train_test_split(
                    X_raw, y, test_size=0.3, random_state=42
                )

                # ── 2. Final model: fit transformer + model on ALL data ──────
                X_processed, transformer = fit_transform_features(
                    X_train,
                    _model_cfg.get("transformation", {}),
                )
                feature_names = list(X_processed.columns)
                target_names = list(y.columns)

                model = build_estimator(_estimator_cls, _model_cfg["params"])
                model.fit(X_processed, y_train)

                # save the transformer for API!
                config = get_lakefs_config()

                fs = LakeFSFileSystem(
                    host=config["endpoint"],
                    username=config["access_key_id"],
                    password=config["secret_access_key"],
                )

                artifact_base_uri = (
                    f"lakefs://{config['repo']}/{_experiment_name}/processed/{_experiment_name}_model"
                )

                with fs.open(f"{artifact_base_uri}/model.joblib", "wb") as f:
                    joblib.dump(model, f)

                with fs.open(f"{artifact_base_uri}/transformer.joblib", "wb") as f:
                    joblib.dump(transformer, f)

                with fs.open(f"{artifact_base_uri}/feature_names.joblib", "wb") as f:
                    joblib.dump(feature_names, f)

                with fs.open(f"{artifact_base_uri}/target_names.joblib", "wb") as f:
                    joblib.dump(target_names, f)

                with fs.open(f"{artifact_base_uri}/cv_metrics.joblib", "wb") as f:
                    joblib.dump(cv_metrics, f)

                with fs.open(f"{artifact_base_uri}/fold_metrics.joblib", "wb") as f:
                    joblib.dump(fold_metrics, f)

                # mlflow.sklearn.log_model(model, "model")
                # mlflow.log_dict(_model_cfg, "experiment_config.json")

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
                    "artifact_base_uri": artifact_base_uri,
                }

                run = mlflow.active_run()
                if run:
                    context.add_output_metadata(
                        {
                            "mlflow_run_id": run.info.run_id,
                            "experiment": _experiment_name,
                            "model_type": _model_type,
                            "feature_set": _model_cfg["feature_set"],
                            "artifact_base_uri": artifact_base_uri,
                            "saved_artifacts": [
                                "model.joblib",
                                "transformer.joblib",
                                "feature_names.joblib",
                                "target_names.joblib",
                                "cv_metrics.joblib",
                                "fold_metrics.joblib",
                            ],
                        }
                    )

            return result

        assets.append(train_model)

    return assets


MODEL_ASSETS = create_model_assets(experiment)
