"""Data Ingestion Asset."""

import os
import dagster as dg
import pandas as pd

from dotenv import load_dotenv
from challenge.defs.io_managers import csv_io_manager
from challenge.defs.utils.metadata_helper import metadata_extractor
from challenge.defs.resources.data_loader import read_and_consolidate_data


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



@dg.asset(group_name="data", io_manager_key="io_manager")
def filtered_data(context: dg.AssetExecutionContext, ingested_data:pd.DataFrame) -> pd.DataFrame:
    """
    Apply mandatory filters and add a configurable f012 flag.

    filter:
    - f023 == 0 
    - f041 == 0 
    - f090 contains more than 5 pairs

    f012 is added as a configurable flag。
    """

    data = ingested_data.copy()

    flag_f012_value = int(os.getenv("FLAG_F012", "2"))# if flag not defined in env, use f012=2

    cond_f023 = pd.to_numeric(data["f023"], errors="coerce").eq(0)
    cond_f041 = pd.to_numeric(data["f041"], errors="coerce").eq(0)

    cond_f090 = (
        data["f090"]
        .fillna("")
        .astype(str)
        .str.strip()
        .apply(lambda value: 0 if value == "" else len(value.split(";")))
        .gt(5)
    )

    data["mandatory_filter"] = (
        cond_f023 & cond_f041 & cond_f090
    )

    data["flag_f012"] = (
        pd.to_numeric(data["f012"], errors="coerce")
        .eq(flag_f012_value)
    )

    filtered = data[data["mandatory_filter"]].drop(columns=["mandatory_filter"]).copy() # only applied man filter

    context.add_output_metadata(
        metadata={
            **metadata_extractor(filtered),
            "f012_value": flag_f012_value,
            "f023_zero_count": int(cond_f023.sum()),
            "f041_zero_count": int(cond_f041.sum()),
            "f090>5_pairs_count": int(cond_f090.sum()),
            "passes_mandatory_filter_count": int(data["mandatory_filter"].sum()),
            "f012_namespace_count_after_filter": int(
                filtered["flag_f012"].sum()
            ),
        }
    )

    return filtered


