"""Asset definitions for data transformation steps."""

import dagster as dg
import pandas as pd

from challenge.defs.utils.config import RANGE_COLUMNS
from challenge.defs.utils.curve_feature_engineering import CurveFeatureExtractor
from challenge.defs.utils.metadata_helper import metadata_extractor

extractor = CurveFeatureExtractor()


@dg.asset(group_name="data", io_manager_key="lakefs_io_manager")
def split_range_data(
    context: dg.AssetExecutionContext, filtered_data: pd.DataFrame
) -> pd.DataFrame:
    """Split the range data in separate columns and convert to numeric."""
    data = filtered_data.copy()
    for col in RANGE_COLUMNS:
        data[[f"{col}_low", f"{col}_high"]] = (
            data[col].str.split("-", expand=True).astype(float)
        )

    data.drop(columns=RANGE_COLUMNS, inplace=True)
    context.add_output_metadata(
        metadata={
            **metadata_extractor(data),
            "filtered_data_info": dg.MetadataValue.text(
                "Range columns f008 and f054 have been split into low and high."
            ),
        }
    )
    return data


@dg.asset(group_name="data", io_manager_key="lakefs_io_manager")
def add_graph_features(
    context: dg.AssetExecutionContext, split_range_data: pd.DataFrame
) -> pd.DataFrame:
    """Add graph features."""
    df = split_range_data.copy()

    df_features = extractor.transform(df)

    context.add_output_metadata(
        metadata={
            **metadata_extractor(df_features),
            "filtered_data_info": dg.MetadataValue.text(
                "New graph related data columns created from f017 and f090."
            ),
        }
    )

    return df_features
