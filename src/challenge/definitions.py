"""Definitions for the challenge data assets."""

from dagster import Definitions, definitions, load_assets_from_package_module

from challenge.defs import assets

asset_defs = load_assets_from_package_module(assets)


@definitions
def defs() -> Definitions:
    """Define the assets for the bike rental data.

    Return a Definitions object containing the assets.
    """
    return Definitions(
        assets=asset_defs,
    )
