"""Generate model metrics assets."""

import dagster as dg

from challenge.defs.utils.config import experiment


# def create_model_metrics_assets(
#     experiment_cfg: dict,
# ):
#     """Create Model Metrics Assets."""
#     assets = []
#
#     for model_name in experiment_cfg.keys():
#
#         @dg.asset(
#             name=f"{model_name}_model_metrics",
#             group_name="model_train_eval",
#             ins={
#                 "model_result": dg.AssetIn(
#                     f"{model_name}_model",
#                     metadata={"lakefs_branch": model_name},
#                 )
#             },
#             io_manager_key="lakefs_io_manager",
#             metadata={
#                 "lakefs_branch": model_name,
#                 "promote_to": "dev"
#             },
#         )
#         def model_metrics(context: dg.AssetExecutionContext, model_result):
#             cv_metrics = model_result.get("cv_metrics", {})
#             feature_names = model_result.get("feature_names", [])
#
#             metadata = dict(cv_metrics)
#             metadata["feature_names"] = dg.MetadataValue.json(feature_names)
#
#             context.add_output_metadata(metadata)
#             return model_result
#
#         assets.append(model_metrics)
#
#     return assets
#
#
# MODEL_METRICS_ASSETS = create_model_metrics_assets(experiment)
