"""Data Ingestion Asset."""

import os

import dagster as dg
import pandas as pd
from dotenv import load_dotenv

from challenge.defs.utils.metadata_helper import metadata_extractor
from challenge.defs.resources.data_loader import read_and_consolidate_data
from challenge.defs.utils.lakefs_utils import upload_and_commit_file

load_dotenv()


@dg.asset
def data_ingestion(context: dg.AssetExecutionContext) -> pd.DataFrame:
    """Ingests data from CSV files and returns a consolidated DataFrame.

    set .env file with RAW_DATA_FOLDER variable,
    pointing to the folder containing all CSV files.
    """
    raw_data_folder = os.getenv("RAW_DATA_FOLDER")
    ingested_data_dir = os.getenv("INGESTED_DATA_DIR")
    # lakefs_ingested_path = os.getenv("LAKEFS_INGESTED_PATH")

    main_data = read_and_consolidate_data(raw_data_folder)

    # output the ingested csv file.
    output_path = ingested_data_dir + "/ingested_data.csv"
    main_data.to_csv(output_path, index=False)

    # lakefs_result = upload_and_commit_file(
    #     local_file_path=output_path,
    #     lakefs_object_path=lakefs_ingested_path,
    #     commit_message="Ingest raw material CSV files into consolidated dataset",
    #     commit_metadata={
    #         "dagster_asset": "data_ingestion",
    #         "num_rows": str(len(main_data)),
    #         "num_columns": str(len(main_data.columns)),
    #     },
    # )

    context.add_output_metadata(
        metadata={
            **metadata_extractor(main_data),
            "local_output_path": dg.MetadataValue.path(output_path),
            # "lakefs_uri": dg.MetadataValue.text(lakefs_result["lakefs_uri"]),
            # "lakefs_commit_id": dg.MetadataValue.text(lakefs_result["commit_id"]),
        }
    )

    return main_data
