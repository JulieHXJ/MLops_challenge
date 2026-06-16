"""Asset definitions for lakeFS-related data operations."""

import os
import tempfile

import dagster as dg
import pandas as pd
from dotenv import load_dotenv, find_dotenv

from challenge.defs.utils.lakefs_helper import upload_and_commit_file

load_dotenv(find_dotenv())


# @dg.asset(group_name="lakefs")
# def upload_filtered_data(
#     context: dg.AssetExecutionContext,
#     filtered_data: pd.DataFrame,
# ) -> dg.MaterializeResult:
#     """
#     Upload filtered_data to lakeFS and commit the branch.
#     """

#     lakefs_object_path = os.getenv(
#         "LAKEFS_FILTERED_PATH",
#         "processed/filtered_data.csv",
#     )

#     local_file_path = None

#     try:
#         with tempfile.NamedTemporaryFile(
#             mode="w",
#             suffix=".csv",
#             delete=False,
#         ) as tmp_file:
#             local_file_path = tmp_file.name
#             filtered_data.to_csv(local_file_path, index=False)

#         result = upload_and_commit_file(
#             local_file_path=local_file_path,
#             lakefs_object_path=lakefs_object_path,
#             commit_message="Update filtered data asset",
#             commit_metadata={
#                 "asset": "filtered_data",
#                 "rows": str(len(filtered_data)),
#                 "columns": str(len(filtered_data.columns)),
#             },
#         )
#     finally:
#         if local_file_path and os.path.exists(local_file_path):
#             os.remove(local_file_path)

#     metadata = {
#     "lakefs_uri": dg.MetadataValue.text(result["lakefs_uri"]),
#     "committed": result["committed"],
#     "rows_uploaded": len(filtered_data),
#     "columns_uploaded": len(filtered_data.columns),
#     "lakefs_object_path": dg.MetadataValue.text(lakefs_object_path),
# }

#     if result["commit_id"] is not None:
#         metadata["commit_id"] = dg.MetadataValue.text(result["commit_id"])
#     else:
#         metadata["commit_id"] = dg.MetadataValue.text(
#             "No new commit: no changes detected"
#         )

#     return dg.MaterializeResult(metadata=metadata)