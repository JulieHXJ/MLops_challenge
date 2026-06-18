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
from challenge.defs.utils.metadata_helper import metadata_extractor

load_dotenv()


@dg.asset(group_name="data", io_manager_key="io_manager")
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


@dg.asset(group_name="data", io_manager_key="lakefs_io_manager")
def filtered_data(
    context: dg.AssetExecutionContext, ingested_data: pd.DataFrame
) -> pd.DataFrame:
    """Apply mandatory filters and add a configurable f012 flag.

    filter:
    - f023 == 0
    - f041 == 0
    - f090 contains more than 5 pairs

    f012 is added as a configurable flag。
    """
    data = ingested_data.drop(
        columns=["f052", "f088", "f005"], errors="ignore"
    ).copy()

    cond_f023 = pd.to_numeric(data["f023"], errors="coerce").eq(
        MANDATORY_FILTERS["f023"]
    )

    cond_f041 = pd.to_numeric(data["f041"], errors="coerce").eq(
        MANDATORY_FILTERS["f041"]
    )

    f090_config = SEQUENCE_PAIR_COUNT_FILTERS["f090"]

    cond_f090 = (
        data["f090"]
        .fillna("")
        .astype(str)
        .str.strip()
        .apply(
            lambda value: (
                0 if value == "" else len(value.split(f090_config["separator"]))
            )
        )
        .gt(f090_config["min_pairs"])
    )

    data["mandatory_filter"] = cond_f023 & cond_f041 & cond_f090

    flag_f012_value = QUALITY_FLAG_FILTERS["f012"]

    data["flag_f012"] = pd.to_numeric(data["f012"], errors="coerce").eq(
        flag_f012_value
    )

    filtered = (
        data[data["mandatory_filter"]]
        .drop(columns=["mandatory_filter", "f023", "f041"])
        .copy()
    )

    # drop rows having null values in f017 and f067
    df_filtered = filtered.dropna(subset=["f017", "f090", "f067"]).copy()

    context.add_output_metadata(
        metadata={
            **metadata_extractor(df_filtered),
            "f012_flag_value": flag_f012_value,
            "f023_zero_count": int(cond_f023.sum()),
            "f041_zero_count": int(cond_f041.sum()),
            "f090_more_than_5_pairs_count": int(cond_f090.sum()),
            "passes_mandatory_filter_count": int(
                data["mandatory_filter"].sum()
            ),
            "f012_flag_count_after_filter": int(df_filtered["flag_f012"].sum()),
        }
    )

    return df_filtered
