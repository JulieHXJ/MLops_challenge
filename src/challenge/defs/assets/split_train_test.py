"""Split train test asset module."""

import dagster as dg
import pandas as pd
from sklearn.model_selection import train_test_split

from challenge.defs.utils import experiment_partitions
from challenge.defs.utils.metadata_helper import metadata_extractor
from challenge.defs.utils.config import TARGETS


@dg.multi_asset(
    outs={
        "train_df": dg.AssetOut(io_manager_key="lakefs_io_manager"),
        "test_df": dg.AssetOut(io_manager_key="lakefs_io_manager"),
    },
    group_name="model_train_eval",
    partitions_def=experiment_partitions,
)
def split_train_test(
    context: dg.AssetExecutionContext,
    added_graph_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the data into training and testing sets."""
    data = added_graph_features.copy()
    data = data.dropna(subset=TARGETS)
    data = data.fillna(0)
    train_df, test_df = train_test_split(data, test_size=0.2, random_state=42)

    context.add_output_metadata(
        output_name="train_df", metadata=metadata_extractor(train_df)
    )
    context.add_output_metadata(
        output_name="test_df", metadata=metadata_extractor(test_df)
    )

    return train_df, test_df
