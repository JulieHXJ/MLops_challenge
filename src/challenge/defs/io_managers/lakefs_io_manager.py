"""Dagster IO manager for storing pandas DataFrame assets in lakeFS."""

from typing import Any

import dagster as dg
import pandas as pd
from lakefs.exceptions import BadRequestException
from lakefs_spec import LakeFSFileSystem

from challenge.defs.utils.lakefs_helper import (
    commit_lakefs_branch,
    get_lakefs_config,
)


class LakeFSCSVIOManager(dg.IOManager):
    """Store and load pandas DataFrame assets as CSV files in lakeFS.

    Output path pattern:
        lakefs://<repo>/<branch>/<base_path>/<asset_name>.csv
    """

    def __init__(self, base_path: str = "processed"):
        """Init LakeFSCSVIOManager with base path."""
        self.base_path = base_path.strip("/")

    def _get_fs(self) -> LakeFSFileSystem:
        """Get LakeFS file system."""
        config = get_lakefs_config()

        return LakeFSFileSystem(
            host=config["endpoint"],
            username=config["access_key_id"],
            password=config["secret_access_key"],
        )

    def _get_lakefs_uri(self, context: Any) -> str:
        """Get LakeFS URI."""
        config = get_lakefs_config()

        asset_path = "/".join(context.asset_key.path)
        object_path = f"{self.base_path}/{asset_path}.csv"

        return f"lakefs://{config['repo']}/{config['branch']}/{object_path}"

    def handle_output(
        self,
        context: dg.OutputContext,
        obj: pd.DataFrame,
    ) -> None:
        """Write a pandas DataFrame output to lakeFS and commit the branch."""
        if not isinstance(obj, pd.DataFrame):
            raise TypeError(
                f"LakeFSCSVIOManager only supports pandas DataFrame outputs. "
                f"Got {type(obj)} for asset {context.asset_key}."
            )

        lakefs_uri = self._get_lakefs_uri(context)
        fs = self._get_fs()

        with fs.open(lakefs_uri, "wb") as file:
            obj.to_csv(file, index=False)

        commit_id = None
        committed = False

        try:
            commit_id = commit_lakefs_branch(
                message=f"Update asset {context.asset_key.to_user_string()}",
                metadata={
                    "asset": context.asset_key.to_user_string(),
                    "rows": str(len(obj)),
                    "columns": str(len(obj.columns)),
                    "lakefs_uri": lakefs_uri,
                },
            )
            committed = commit_id is not None

        except BadRequestException as error:
            if "no changes" not in str(error).lower():
                raise

        metadata = {
            "lakefs_uri": dg.MetadataValue.text(lakefs_uri),
            "rows": len(obj),
            "columns": len(obj.columns),
            "committed": committed,
        }

        if commit_id is not None:
            metadata["commit_id"] = dg.MetadataValue.text(commit_id)
        else:
            metadata["commit_id"] = dg.MetadataValue.text(
                "No new commit: no changes detected"
            )

        context.add_output_metadata(metadata)

    def load_input(self, context: dg.InputContext) -> pd.DataFrame:
        """Load a pandas DataFrame input from lakeFS."""
        lakefs_uri = self._get_lakefs_uri(context)
        fs = self._get_fs()

        with fs.open(lakefs_uri, "rb") as file:
            return pd.read_csv(file)
