"""Data Ingestion Asset."""

import os

import dagster as dg
import pandas as pd
from dotenv import load_dotenv

from challenge.defs.io_managers import csv_io_manager
from challenge.defs.utils.metadata_helper import metadata_extractor
from challenge.defs.resources.data_loader import read_and_consolidate_data
from challenge.lakefs.utils import upload_and_commit_file

load_dotenv()


@dg.asset(io_manager_key="io_manager")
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

    context.add_output_metadata(metadata=metadata_extractor(main_data))

    return main_data
