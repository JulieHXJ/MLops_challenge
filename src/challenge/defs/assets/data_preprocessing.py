"""Data Ingestion Asset."""

import os

import dagster as dg
import pandas as pd
from dotenv import load_dotenv

from challenge.defs.resources.data_loader import read_and_consolidate_data
from challenge.defs.utils.config import (
    MANDATORY_FILTERS,
    QUALITY_FLAG_FILTERS,
    SEQUENCE_PAIR_COUNT_FILTERS,
)
from challenge.defs.utils.data_preprocessing_helper import filter_material_data
from challenge.defs.utils.metadata_helper import metadata_extractor

load_dotenv()


@dg.asset(group_name="data_preprocessing", io_manager_key="io_manager")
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
            f"RAW_DATA_FOLDER does not exist: {data_folder}"
        )

    data = read_and_consolidate_data(data_folder)

    context.add_output_metadata(
        metadata={
            **metadata_extractor(data),
            "raw_data_folder": dg.MetadataValue.text(data_folder),
        }
    )
    return data


@dg.asset(group_name="data_preprocessing", io_manager_key="io_manager")
def filtered_data(
    context: dg.AssetExecutionContext, ingested_data: pd.DataFrame
) -> pd.DataFrame:
    """Apply mandatory filters and add a configurable f012 flag.

    filter:
    - f023 == 0
    - f041 == 0
    - f090 contains more than 5 pairs

    f012 is added as a configurable flag。

    Drop columns having 35% + null values (f014, f059)
    Drop rows with null values for f017 and f069

    Drop duplicate rows!!
    """
    filtered_df, metadata = filter_material_data(
        ingested_data,
        mandatory_filters=MANDATORY_FILTERS,
        quality_flag_filters=QUALITY_FLAG_FILTERS,
        sequence_pair_count_filters=SEQUENCE_PAIR_COUNT_FILTERS,
    )

    context.add_output_metadata(metadata)

    return filtered_df
