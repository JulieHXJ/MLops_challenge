"""Training asset module."""

# import os
# from typing import Any
#
# import dagster as dg
# import mlflow
# import pandas as pd

# from challenge.defs.utils import experiment, experiment_partitions
# from challenge.model_factory.model_factory import ModelFactory
# from challenge.model_factory.trainer import Trainer
#
#
# @dg.asset(
#     group_name="model_train_eval",
#     io_manager_key="lakefs_io_manager",
#     # partitions_def=experiment_partitions,
# )
# def train_and_score_model(
#     context: dg.AssetExecutionContext,
#     train_df: pd.DataFrame,
#     test_df: pd.DataFrame,
# ) -> Any:
#     """Train and evaluate the specific model in the experiment config."""
#     mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
#     mlflow.set_experiment("Model Training and Evaluation")
#     mlflow.autolog()
#
#     # Get the active experiment from the partition key!
#     experiment_name = context.partition_key
#     experiment_config = experiment[experiment_name]
#
#     # Extract dynamic features and targets based on the config
#     features = experiment_config["features"]
#     targets = experiment_config["targets"]
#
#     X_train = train_df[features]
#     y_train = train_df[targets]
#     X_test = test_df[features]
#     y_test = test_df[targets]
#
#     with mlflow.start_run(run_name=experiment_name):
#         model_name = experiment_name
#         current_params = experiment_config.get("params", {})
#         transformation = experiment_config.get("transformation", {})
#
#         model = ModelFactory.create(
#             model_name=model_name,
#             params=current_params,
#             transformation=transformation
#         )
#         trainer = Trainer(model)
#
#         # Train and Evaluate
#         trainer.fit(X_train, y_train)
#         metrics = trainer.evaluate(X_test, y_test)
#
#         # Log params and metrics to MLflow
#         mlflow.log_params(current_params)
#         mlflow.log_metrics(metrics)
#
#         # Log LakeFS Metadata to MLflow tags
#         from challenge.defs.utils.lakefs_helper import get_lakefs_branch_head
#         data_commit_hash = get_lakefs_branch_head(experiment_name)
#
#         mlflow.set_tag("lakefs_branch", experiment_name)
#         if data_commit_hash:
#             mlflow.set_tag("lakefs_data_commit_hash", data_commit_hash)
#
#         mlflow.log_dict(experiment_config, "experiment_config.json")
#
#         # Log metrics to Dagster Metadata
#         metadata = {
#             "features": dg.MetadataValue.json(features),
#             "targets": dg.MetadataValue.json(targets),
#         }
#         for k, v in metrics.items():
#             metadata[k] = dg.MetadataValue.float(v)
#
#         context.add_output_metadata(metadata=metadata)
#
#         run = mlflow.active_run()
#         if run:
#             setattr(model, "_mlflow_run_id", run.info.run_id)
#
#     return model









# import dagster as dg
# import mlflow
# import pandas as pd

# from challenge.defs.utils import experiment, experiment_partitions
# from challenge.model_factory.model_factory import ModelFactory
# from challenge.model_factory.trainer import Trainer

# from challenge.model_factory import ModelFactory, Trainer
# from challenge.mlflow_module.evaluation import log_feature_metadata, evaluate_multioutput_model

# from dotenv import load_dotenv

# load_dotenv()

# # @dg.asset(
# #     group_name="model_train_eval",
# #     io_manager_key="lakefs_io_manager",
# #     partitions_def=experiment_partitions,
# # )
# # def train_and_score_model(
# # from challenge.defs.utils.config import (
# #     NON_FEATURE_COLUMNS, 
# #     TARGETS, 
# #     MAX_RMSE_TO_REGISTER,
# #     REGISTERED_MODEL_NAME,
# #     params

# # )

# def prepare_multioutput_data(
#     train_df: pd.DataFrame,
#     test_df: pd.DataFrame,
#     targets: list[str],
#     non_feature_columns: list[str],
# ):
#     """Prepare feature and target matrices for multi-output regression."""
#     excluded = set(targets + non_feature_columns)

#     features = [
#         col
#         for col in train_df.columns
#         if col not in excluded
#         and pd.api.types.is_numeric_dtype(train_df[col])
#     ]

#     X_train = train_df[features]
#     y_train = train_df[targets]
#     X_test = test_df[features]
#     y_test = test_df[targets]

#     return X_train, y_train, X_test, y_test, features


# def train_evaluate_log_model(
#     model_name: str,
#     model_params: dict,
#     X_train: pd.DataFrame,
#     y_train: pd.DataFrame,
#     X_test: pd.DataFrame,
#     y_test: pd.DataFrame,
#     feature_columns: list[str],
#     target_columns: list[str],
#     registered_model_name: str,
#     max_rmse_to_register: float,
# ) -> dict:
#     """Train one model, evaluate it, and log results to MLflow."""
#     current_params = dict(model_params)
#     scaler_name = current_params.pop("scaler_name", None)

#     model = ModelFactory.create(
#         model_name=model_name,
#         params=current_params,
#         scaler_name=scaler_name,
#     )

#     trainer = Trainer(model)

#     with mlflow.start_run(run_name=f"multioutput_{model_name}") as run:
#         trainer.fit(X_train, y_train)
#         metrics = trainer.evaluate(X_test, y_test)

#         mlflow.log_param("model_type", model_name)
#         mlflow.log_param("scaler_name", scaler_name or "none")
#         mlflow.log_param("n_features", len(feature_columns))
#         mlflow.log_param("n_targets", len(target_columns))
#         mlflow.log_params(current_params)
#         mlflow.log_metrics(metrics)

#         log_feature_metadata(
#             feature_columns=feature_columns,
#             target_columns=target_columns,
#         )

#         mlflow.sklearn.log_model(
#             sk_model=trainer.model,
#             artifact_path="model",
#         )

#         registered_version = None

#         if metrics["rmse"] <= max_rmse_to_register:
#             registered_model = mlflow.register_model(
#                 model_uri=f"runs:/{run.info.run_id}/model",
#                 name=registered_model_name,
#             )
#             registered_version = registered_model.version

#         return {
#             "model_name": model_name,
#             "run_id": run.info.run_id,
#             "artifact_path": "model",
#             "registered_version": registered_version,
#             **metrics,
#         }

    


# @dg.asset(group_name="model_train_eval")
# def model_train_comparision(
#     context: dg.AssetExecutionContext,
#     train_df: pd.DataFrame,
#     test_df: pd.DataFrame,
# ) -> pd.DataFrame:
#     """Train and score all models on the given data."""

#     mlflow.set_tracking_uri(
#         os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
#     )
#     mlflow.set_experiment(
#         os.getenv("MLFLOW_EXPERIMENT_NAME", "mlchallenge")
#     )


#     X_train, y_train, X_test, y_test, feature_columns = prepare_multioutput_data(
#         train_df=train_df,
#         test_df=test_df,
#         targets=TARGETS,
#         non_feature_columns=NON_FEATURE_COLUMNS,
#     )

#     score_rows = []

#     for model_name in ModelFactory.REGISTRY:
#         result = train_evaluate_log_model(
#             model_name=model_name,
#             model_params=params.get(model_name, {}),
#             X_train=X_train,
#             y_train=y_train,
#             X_test=X_test,
#             y_test=y_test,
#             feature_columns=feature_columns,
#             target_columns=TARGETS,
#             registered_model_name=REGISTERED_MODEL_NAME,
#             max_rmse_to_register=MAX_RMSE_TO_REGISTER,
#         )
#         score_rows.append(result)

#     scores_df = (
#         pd.DataFrame(score_rows)
#         .sort_values("rmse")
#         .reset_index(drop=True)
#     )

#     context.add_output_metadata(
#         {
#             "n_models": len(scores_df),
#             "n_features": len(feature_columns),
#             "targets": dg.MetadataValue.json(TARGETS),
#             "best_model": scores_df.iloc[0]["model_name"],
#             "best_rmse": float(scores_df.iloc[0]["rmse"]),
#             "registered_models": int(scores_df["registered_version"].notna().sum()),
#             "score_table": dg.MetadataValue.md(
#                 scores_df[
#                     [
#                         "model_name",
#                         "mae",
#                         "rmse",
#                         "r2",
#                         "registered_version",
#                         "run_id",
#                     ]
#                 ].to_markdown(index=False)
#             ),
#         }
#     )

#     return scores_df

