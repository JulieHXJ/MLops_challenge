"""An IOManager that saves DataFrames to CSV files and loads them back."""

import os

import pandas as pd
from dagster import IOManager


class CsvIOManager(IOManager):
    """An IOManager that saves DataFrames to CSV files and loads them back."""

    def __init__(self, base_dir: str | None = None):
        """IOManager that Handle IO."""
        self.base_dir = base_dir or os.getenv(
            "PROCESSED_DATA_DIR", "data/processed"
        )

    def handle_output(self, context, obj):
        """Save the output DataFrame to a CSV file named after the asset."""
        os.makedirs(self.base_dir, exist_ok=True)

        asset_name = context.asset_key.path[-1]
        path = os.path.join(self.base_dir, f"{asset_name}.csv")

        obj.to_csv(path, index=False)
        context.log.info(f"Saved asset to {path}")

    def load_input(self, context):
        """Load an asset from a CSV file based on the upstream asset name."""
        upstream_asset = context.upstream_output.asset_key.path[-1]
        path = os.path.join(self.base_dir, f"{upstream_asset}.csv")

        context.log.info(f"Loading asset from {path}")

        return pd.read_csv(path)
