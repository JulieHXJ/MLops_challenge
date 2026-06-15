"""Data Ingestion Asset."""

import os

import dagster as dg
import pandas as pd
from dotenv import load_dotenv

from challenge.defs.io_managers import csv_io_manager
from challenge.defs.utils.metadata_helper import metadata_extractor
from challenge.defs.resources.data_loader import read_and_consolidate_data
# from challenge.lakefs.utils import upload_and_commit_file

load_dotenv()


@dg.asset(io_manager_key="io_manager")
def ingested_data(context: dg.AssetExecutionContext) -> pd.DataFrame:
    """Ingests data from CSV files and returns a consolidated DataFrame.

    set .env file with RAW_DATA_FOLDER variable,
    pointing to the folder containing all CSV files.
    """
    data_folder = os.getenv("RAW_DATA_FOLDER")


    if data_folder is None:
        raise ValueError(
            "RAW_DATA_FOLDER is not set. Please define it in your .env file."
        )

    if not os.path.isdir(data_folder):
        raise FileNotFoundError(
            f"RAW_DATA_FOLDER does not exist or is not a directory: {data_folder}"
        )

    data = read_and_consolidate_data(data_folder)

    context.add_output_metadata(
        metadata={
            **metadata_extractor(data),
            "raw_data_folder": dg.MetadataValue.text(data_folder),
        }
    )

    return data
