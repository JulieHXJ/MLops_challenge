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

    def _get_branch(self, context: Any) -> str:
        """Resolve the branch from partition, metadata, or fallback to default."""
        config = get_lakefs_config()
        
        # Handle InputContext (Loading data)
        if isinstance(context, dg.InputContext):
            # If the upstream asset has its own partition, use it
            if getattr(context, "has_asset_partitions", False) and context.has_asset_partitions:
                return context.asset_partition_key
            # Otherwise, it's an unpartitioned upstream asset. It should come from the default branch.
            return config["branch"]

        # Handle OutputContext (Saving data)
        if getattr(context, "has_partition_key", False) and context.has_partition_key:
            return context.partition_key
        
        if hasattr(context, "metadata") and context.metadata and "lakefs_branch" in context.metadata:
            return context.metadata["lakefs_branch"]
            
        return config["branch"]

    def _get_lakefs_uri(self, context: Any, ext: str = "csv") -> str:
        """Get LakeFS URI."""
        config = get_lakefs_config()
        branch = self._get_branch(context)

        asset_path = "/".join(context.asset_key.path)
        object_path = f"{self.base_path}/{asset_path}.{ext}"

        return f"lakefs://{config['repo']}/{branch}/{object_path}"

    def handle_output(
        self,
        context: dg.OutputContext,
        obj: Any,
    ) -> None:
        """Write an output to lakeFS and commit the branch."""
        branch = self._get_branch(context)
        
        # If writing to a non-default branch, ensure it exists!
        default_branch = get_lakefs_config()["branch"]
        if branch != default_branch:
            from challenge.defs.utils.lakefs_helper import ensure_lakefs_branch
            ensure_lakefs_branch(branch, source_branch=default_branch)

        is_df = isinstance(obj, pd.DataFrame)
        ext = "csv" if is_df else "joblib"
        
        lakefs_uri = self._get_lakefs_uri(context, ext=ext)
        fs = self._get_fs()

        with fs.open(lakefs_uri, "wb") as file:
            if is_df:
                obj.to_csv(file, index=False)
            else:
                import joblib
                joblib.dump(obj, file)

        commit_id = None
        committed = False

        try:
            import subprocess
            try:
                git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('utf-8').strip()
            except Exception:
                git_commit = "unknown"

            mlflow_run_id = getattr(obj, "_mlflow_run_id", None)

            commit_metadata = {
                "asset": context.asset_key.to_user_string(),
                "type": "DataFrame" if is_df else type(obj).__name__,
                "lakefs_uri": lakefs_uri,
                "git_commit_hash": git_commit,
                "dagster_run_id": context.run_id,
            }
            if mlflow_run_id:
                commit_metadata["mlflow_run_id"] = mlflow_run_id

            if is_df:
                commit_metadata["rows"] = str(len(obj))
                commit_metadata["columns"] = str(len(obj.columns))
                
            commit_id = commit_lakefs_branch(
                message=f"Update asset {context.asset_key.to_user_string()}",
                metadata=commit_metadata,
                branch=branch,
            )
            committed = commit_id is not None
            
            # If we just committed the model, log this new commit ID back to the MLflow run!
            if committed and mlflow_run_id:
                import mlflow
                # Resume the specific MLflow run to add the model's exact commit hash
                with mlflow.start_run(run_id=mlflow_run_id):
                    mlflow.set_tag("lakefs_model_commit_hash", commit_id)

        except BadRequestException as error:
            if "no changes" not in str(error).lower():
                raise

        metadata = {
            "lakefs_uri": dg.MetadataValue.text(lakefs_uri),
            "type": "DataFrame" if is_df else type(obj).__name__,
            "committed": committed,
            "lakefs_branch": dg.MetadataValue.text(branch),
        }
        if is_df:
            metadata["rows"] = len(obj)
            metadata["columns"] = len(obj.columns)

        if commit_id is not None:
            metadata["commit_id"] = dg.MetadataValue.text(commit_id)
        else:
            metadata["commit_id"] = dg.MetadataValue.text(
                "No new commit: no changes detected"
            )

        context.add_output_metadata(metadata)

    def load_input(self, context: dg.InputContext) -> Any:
        """Load an input from lakeFS."""
        # Try CSV first, if it fails, try joblib
        fs = self._get_fs()
        
        csv_uri = self._get_lakefs_uri(context, ext="csv")
        if fs.exists(csv_uri):
            with fs.open(csv_uri, "rb") as file:
                return pd.read_csv(file)
                
        joblib_uri = self._get_lakefs_uri(context, ext="joblib")
        if fs.exists(joblib_uri):
            with fs.open(joblib_uri, "rb") as file:
                import joblib
                return joblib.load(file)
                
        raise FileNotFoundError(f"Could not find .csv or .joblib for {context.asset_key}")

