"""Generate model assets."""

import os

import dagster as dg
import mlflow
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from challenge.defs.utils.config import experiment
from challenge.defs.utils.model_eval_helper import regression_metrics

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

            X_train = ml_ready_dataset["X_train"]
            y_train = ml_ready_dataset["y_train"]

            X_test = ml_ready_dataset["X_test"]
            y_test = ml_ready_dataset["y_test"]

            with mlflow.start_run(run_name=f"{_model_name}_training"):
                model = _estimator_cls(**_model_cfg["params"])

                model.fit(
                    X_train,
                    y_train,
                )

                train_pred = model.predict(X_train)

                test_pred = model.predict(X_test)

                train_metrics = regression_metrics(
                    y_train,
                    train_pred,
                )

                test_metrics = regression_metrics(
                    y_test,
                    test_pred,
                )

                context.add_output_metadata(
                    {
                        "model": _model_name,
                        "train_r2": train_metrics["r2"],
                        "test_r2": test_metrics["r2"],
                        "train_rmse": train_metrics["rmse"],
                        "test_rmse": test_metrics["rmse"],
                        "n_features": X_train.shape[1],
                        "train_rows": len(X_train),
                        "test_rows": len(X_test),
                    }
                )

                result = {
                    "model": model,
                    "train_metrics": train_metrics,
                    "test_metrics": test_metrics,
                    "feature_names": list(X_train.columns),
                }

                run = mlflow.active_run()
                if run:
                    mlflow.set_tag("lakefs_branch", _model_name)
                    context.add_output_metadata(
                        {"mlflow_run_id": run.info.run_id}
                    )
                    result["_mlflow_run_id"] = run.info.run_id

                return result

        assets.append(train_model)

    return assets


MODEL_ASSETS = create_model_assets(experiment)
