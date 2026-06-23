"""Asset definitions for data transformation steps."""

import dagster as dg
import pandas as pd
from challenge.defs.utils.config import SEQUENCE_COLUMNS
from challenge.defs.utils.curve_feature_engineering import CurveFeatureExtractor
from challenge.defs.utils.metadata_helper import metadata_extractor

extractor = CurveFeatureExtractor()


@dg.asset(group_name="feature_engineered", io_manager_key="lakefs_io_manager")
def added_graph_features(
    context: dg.AssetExecutionContext, filtered_data: pd.DataFrame
) -> pd.DataFrame:
    """Add graph features."""
    df = filtered_data.copy()

    df_features = extractor.transform(df)
    df_features = df_features.drop(columns=SEQUENCE_COLUMNS, errors="ignore").copy()

    context.add_output_metadata(
        metadata={
            **metadata_extractor(df_features),
            "filtered_data_info": dg.MetadataValue.text(
                "New graph related data columns created from f017 and f090."
            ),
        }
    )

    return df_features
