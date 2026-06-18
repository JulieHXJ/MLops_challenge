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
#     """Train and evaluate the specific model defined in the experiment config."""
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
#         # Log the full experiment config as a JSON artifact for exact reproducibility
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
#         # Attach the MLflow Run ID to the model so the IO Manager can log it to LakeFS
#         run = mlflow.active_run()
#         if run:
#             setattr(model, "_mlflow_run_id", run.info.run_id)
#
#     # Return the trained pipeline model so it's pickled and saved to the lakeFS branch
#     return model
