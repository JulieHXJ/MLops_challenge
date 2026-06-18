import dagster as dg
from challenge.defs.utils.transformation_helper import (
    fit_transform_features,
    transform_features,
)
import pandas as pd
from challenge.defs.utils.config import experiment

def generate_ml_ready_assets(experiment_cfg: dict):

    assets = []

    for model_name, model_cfg in experiment_cfg.items():

        features = model_cfg["features"]
        target = model_cfg["targets"]

        @dg.asset(
            name=f"{model_name}_ml_ready_dataset",
            group_name="model_train_eval",
            ins={
                "train_df": dg.AssetIn("train_df"),
                "test_df": dg.AssetIn("test_df"),
            },
            io_manager_key="lakefs_io_manager",
        )
        def ml_ready_dataset(
                context: dg.AssetExecutionContext,
                train_df: pd.DataFrame,
                test_df: pd.DataFrame,
                *,
                _features=features,
                _target=target,
                _model_name=model_name,
                _model_cfg=model_cfg,
        ):
            # -------------------------
            # Feature selection
            # -------------------------

            X_train = train_df[_features].copy()
            y_train = train_df[_target].copy()

            X_test = test_df[_features].copy()
            y_test = test_df[_target].copy()

            # -------------------------
            # Train preprocessing
            # -------------------------

            X_train_processed, transformer = (
                fit_transform_features(
                    X_train,
                    _model_cfg.get(
                        "transformations",
                        {},
                    ),
                )
            )

            # -------------------------
            # Test preprocessing
            # -------------------------

            X_test_processed = transform_features(
                X_test,
                transformer,
            )

            context.add_output_metadata(
                {
                    "model": _model_name,
                    "target": _target,
                    "n_features": len(_features),
                    "train_rows": len(X_train_processed),
                    "test_rows": len(X_test_processed),
                    "features": ", ".join(_features),
                }
            )

            return {
                "X_train": X_train_processed,
                "y_train": y_train,
                "X_test": X_test_processed,
                "y_test": y_test,
                "feature_names": list(
                    X_train_processed.columns
                ),
            }

        assets.append(
            ml_ready_dataset
        )

    return assets

ML_READY_ASSETS = generate_ml_ready_assets(experiment)