"""Data Ingestion Asset."""

import os

import dagster as dg
import pandas as pd
from dotenv import load_dotenv

from challenge.defs.io_managers import csv_io_manager
from challenge.defs.utils.data_ingestion_helper import metadata_extractor

load_dotenv()


def _read_and_consolidate_data(folder: str) -> pd.DataFrame:
    """Read the data from the given folder and.

    return a consolidated DataFrame.
    """
    try:
        main_data = pd.DataFrame()
        for i in range(1, 700):
            data = pd.read_csv(f"{folder}/material{i:03d}.csv")
            data = data.T
            data.columns = data.iloc[0]
            data = data.drop(data.index[0])
            main_data = pd.concat([main_data, data], ignore_index=True)
        main_data = main_data.reset_index(drop=True)
        return main_data
    except Exception as e:
        raise Exception(f"error occurred while processing data: {e}")


@dg.asset(io_manager_key="io_manager")
def data_ingestion(context: dg.AssetExecutionContext) -> pd.DataFrame:
    """Ingests data from CSV files and returns a consolidated DataFrame.

    set .env file with DATA_FOLDER variable
    pointing to the folder containing the CSV files.
    """
    data_folder = os.getenv("RAW_DATA_FOLDER")

    main_data = _read_and_consolidate_data(data_folder)

    context.add_output_metadata(metadata=metadata_extractor(main_data))
    return main_data
