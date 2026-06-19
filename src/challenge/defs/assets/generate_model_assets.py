"""Generate model assets."""

import os

import dagster as dg
import mlflow
from sklearn.ensemble import RandomForestRegressor
import os

import dagster as dg
import mlflow

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

from challenge.defs.utils.config import experiment
from challenge.defs.utils.model_eval_helper import evaluate_multioutput_model



MODEL_REGISTRY = {
    "ridge": Ridge,
    "elastic_net": ElasticNet,
    "extra_trees": ExtraTreesRegressor,
    "xgboost": XGBRegressor,
    "catboost": CatBoostRegressor,
}

NON_ESTIMATOR_PARAMS = {
    "scaler_name",
    "multioutput_wrapper",
}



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

    for experiment_name, exp_cfg in experiment_cfg.items():
        model_type = exp_cfg["model"]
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
            _exp_cfg=exp_cfg,
        ):
            
            X_train = ml_ready_dataset["X_train"]
            y_train = ml_ready_dataset["y_train"]

            X_test = ml_ready_dataset["X_test"]
            y_test = ml_ready_dataset["y_test"]

            with mlflow.start_run(run_name=f"{_experiment_name}_training"):
                model = build_estimator(
                    model_type=_model_type,
                    params=_exp_cfg["params"],
                )
                 
                # model = _estimator_cls(**model_params)
                model.fit(
                    X_train,
                    y_train,
                )

                train_pred = model.predict(X_train)
                test_pred = model.predict(X_test)

                train_metrics = evaluate_multioutput_model(
                    y_train,
                    train_pred,
                )

                test_metrics = evaluate_multioutput_model(
                    y_test,
                    test_pred,
                )

                mlflow.log_dict(_exp_cfg, "experiment_config.json")

                result = {
                    "model": model,
                    "train_metrics": train_metrics,
                    "test_metrics": test_metrics,
                    "feature_names": list(X_train.columns),
                }

                run = mlflow.active_run()
                if run:
                    mlflow.set_tag("experiment", _experiment_name)
                    mlflow.set_tag("model_type", _model_type)
                    mlflow.set_tag("feature_set", _exp_cfg["feature_set"])
                    mlflow.set_tag("lakefs_branch", _experiment_name)

                    mlflow.log_metrics(train_metrics)
                    mlflow.log_metrics(test_metrics)

                    context.add_output_metadata(
                        {
                            "mlflow_run_id": run.info.run_id,
                            "experiment": _experiment_name,
                            "model_type": _model_type,
                            "feature_set": _exp_cfg["feature_set"],
                            "n_features": len(result["feature_names"]),
                        }
                    )


                return result

        assets.append(train_model)

    return assets


MODEL_ASSETS = create_model_assets(experiment)
