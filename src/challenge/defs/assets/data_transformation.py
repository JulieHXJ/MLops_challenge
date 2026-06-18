"""Asset definitions for data transformation steps."""

import dagster as dg
import pandas as pd

from challenge.defs.utils.data_preprocessing_helper import split_range_columns
from challenge.defs.utils.curve_feature_engineering import CurveFeatureExtractor
from challenge.defs.utils.metadata_helper import metadata_extractor

extractor = CurveFeatureExtractor()


@dg.asset(group_name="data", io_manager_key="io_manager")
def splited_range_data(
    context: dg.AssetExecutionContext, filtered_data: pd.DataFrame
) -> pd.DataFrame:
    """Split the range data in separate columns and convert to numeric."""
    data = split_range_columns(filtered_data)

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
def added_graph_features(
    context: dg.AssetExecutionContext, splited_range_data: pd.DataFrame
) -> pd.DataFrame:
    """Add graph features."""
    df = splited_range_data.copy()

    df_features = extractor.transform(df)
    df_features = df_features.drop(columns=["f017", "f090"], errors="ignore").copy()

    context.add_output_metadata(
        metadata={
            **metadata_extractor(df_features),
            "filtered_data_info": dg.MetadataValue.text(
                "New graph related data columns created from f017 and f090."
            ),
        }
    )

    return df_features
