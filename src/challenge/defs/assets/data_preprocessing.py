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
    Drop rows with null values for f017 and f067

    Drop duplicate rows!!
    drop f017 with y_value >= 1.0
    """
    data = ingested_data.drop(
        columns=["f052", "f088", "f005"],
        errors="ignore",
    ).copy()


    filtered_df, metadata = filter_material_data(
        data,
        mandatory_filters=MANDATORY_FILTERS,
        quality_flag_filters=QUALITY_FLAG_FILTERS,
        sequence_pair_count_filters=SEQUENCE_PAIR_COUNT_FILTERS,
    )

    before_f017_filter = len(filtered_df)

    f017_y_above_1 = filtered_df["f017"].apply(
        lambda s: any(
            float(pair.split(",")[1]) >= 1.0
            for pair in str(s).split(";")
            if pair.strip()
        )
    )

    filtered_df = filtered_df.loc[~f017_y_above_1].copy()

    f017_y_above_1_removed = before_f017_filter - len(filtered_df)

    metadata.update(
        {
            "rows_before_f017_y_filter": before_f017_filter,
            "f017_y_above_1_removed": f017_y_above_1_removed,
            "rows_after_f017_y_filter": len(filtered_df),
        }
    )

    context.add_output_metadata(metadata)

    return filtered_df
