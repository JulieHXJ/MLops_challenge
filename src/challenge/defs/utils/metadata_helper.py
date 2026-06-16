"""Init for assets helper."""

import pandas as pd
from dagster import MetadataValue


def metadata_extractor(data: pd.DataFrame) -> dict:
    """Extract metadata from the given data and return a dictionary."""
    try:
        metadata = {
            "num_rows": MetadataValue.int(len(data)),
            "num_columns": MetadataValue.int(len(data.columns)),
            "cols_dtypes": MetadataValue.json(
                {col: str(dtype) for col, dtype in data.dtypes.items()}
            ),
            "data.head()": MetadataValue.md(data.head().to_markdown()),
        }
        return metadata
    except Exception as e:
        raise Exception(f"error occurred while extracting metadata: {e}")
