import tempfile

import dagster as dg
import pandas as pd

from challenge.lakefs.utils import upload_and_commit_file

# @dg.asset(group_name="lakefs")
# def upload_filtered_data_to_lakefs(
#     context: dg.AssetExecutionContext,
#     filtered_data: pd.DataFrame,
# ) -> dict:
#     """
#     Upload filtered_data to lakeFS and commit the branch.
#     """

#     with tempfile.NamedTemporaryFile(
#         mode="w",
#         suffix=".csv",
#         delete=False,
#     ) as tmp_file:
#         local_file_path = tmp_file.name
#         filtered_data.to_csv(tmp_file.name, index=False)

#     result = upload_and_commit_file(
#         local_file_path=local_file_path,
#         lakefs_object_path="data/filtered_data.csv",
#         commit_message="Add filtered data asset",
#         commit_metadata={
#             "asset": "filtered_data",
#             "rows": str(len(filtered_data)),
#             "columns": str(len(filtered_data.columns)),
#         },
#     )

#     context.add_output_metadata(
#         metadata={
#             "lakefs_uri": dg.MetadataValue.text(result["lakefs_uri"]),
#             "commit_id": dg.MetadataValue.text(result["commit_id"]),
#             "rows_uploaded": len(filtered_data),
#         }
#     )

#     return result