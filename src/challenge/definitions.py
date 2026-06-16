"""Definitions for the challenge data assets."""

from dagster import Definitions, definitions, load_assets_from_package_module

from challenge.defs import assets
from challenge.defs.io_managers.csv_io_manager import CsvIOManager
from challenge.defs.io_managers.lakefs_io_manager import LakeFSCSVIOManager

asset_defs = load_assets_from_package_module(assets)


@definitions
def defs() -> Definitions:
    """Define the assets for the bike rental data.

    Return a Definitions object containing the assets.
    """
    return Definitions(
        assets=asset_defs,
        resources={
            "io_manager": CsvIOManager(base_dir="data/processed"),
            "lakefs_io_manager": LakeFSCSVIOManager(base_path="data/processed"),
        },
    )
