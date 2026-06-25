"""Dagster IO manager for storing pandas DataFrame assets in lakeFS."""

from typing import Any

import dagster as dg
import pandas as pd
from lakefs.exceptions import BadRequestException
from lakefs_spec import LakeFSFileSystem

from challenge.defs.utils.lakefs_helper import (
    commit_lakefs_branch,
    get_lakefs_config,
    ensure_lakefs_branch,
)

_cached_git_commit = None
_cached_fs = None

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
        global _cached_fs
        if _cached_fs is None:
            config = get_lakefs_config()
            _cached_fs = LakeFSFileSystem(
                host=config["endpoint"],
                username=config["access_key_id"],
                password=config["secret_access_key"],
            )
        return _cached_fs

    def _get_branch(self, context: Any) -> str:
        """Resolve the branch from partition, metadata or fallback to default."""
        config = get_lakefs_config()

        # Check partitions first
        if (
            getattr(context, "has_asset_partitions", False)
            and context.has_asset_partitions
        ):
            return context.asset_partition_key
        if (
            getattr(context, "has_partition_key", False)
            and context.has_partition_key
        ):
            return context.partition_key

        # Check metadata
        if (
            hasattr(context, "metadata")
            and context.metadata
            and "lakefs_branch" in context.metadata
        ):
            return context.metadata["lakefs_branch"]

        if (
            context.definition_metadata
            and "lakefs_branch" in context.definition_metadata
        ):
            return context.definition_metadata["lakefs_branch"]

        return config["source_branch"]

    def _get_lakefs_uri(
        self, context: Any, ext: str = "csv", key: str | None = None
    ) -> str:
        """Get LakeFS URI."""
        config = get_lakefs_config()
        branch = self._get_branch(context)

        asset_path = "/".join(context.asset_key.path)
        if key:
            object_path = f"{self.base_path}/{asset_path}/{key}.{ext}"
        else:
            object_path = f"{self.base_path}/{asset_path}.{ext}"

        return f"lakefs://{config['repo']}/{branch}/{object_path}"

    def handle_output(
        self,
        context: dg.OutputContext,
        obj: Any,
    ) -> None:
        """Write an output to lakeFS and commit the branch."""
        config = get_lakefs_config()
        branch = self._get_branch(context)
        
        source_branch = config["source_branch"]
        champion_branch = config["champion_branch"]

        if (
            hasattr(context, "metadata")
            and context.metadata
            and "source_branch" in context.metadata
        ):
            source_branch = context.metadata["source_branch"]
        elif (
            getattr(context, "definition_metadata", None)
            and "source_branch" in context.definition_metadata
        ):
            source_branch = context.definition_metadata["source_branch"]

        promote_to = None
        if hasattr(context, "metadata") and context.metadata and "promote_to" in context.metadata:
            promote_to = context.metadata["promote_to"]
        elif getattr(context, "definition_metadata", None) and "promote_to" in context.definition_metadata:
            promote_to = context.definition_metadata["promote_to"]
        
        if promote_to is True or promote_to == "champion":
            promote_to = champion_branch

        # ensure experiemnt branched and champion branches exist
        ensure_lakefs_branch(branch = branch, source_branch = source_branch)

        if promote_to and promote_to != branch:
            ensure_lakefs_branch(branch=promote_to, source_branch=source_branch)

        is_df = isinstance(obj, pd.DataFrame)
        is_dict = isinstance(obj, dict)
        
        mlflow_run_id = None
        if is_dict and "_mlflow_run_id" in obj:
            mlflow_run_id = obj.get("_mlflow_run_id")
            
        obj_type = (
            "dict"
            if is_dict
            else ("DataFrame" if is_df else type(obj).__name__)
        )

        fs = self._get_fs()

        def _write_obj(item: Any, uri: str):
            is_item_df = isinstance(item, (pd.DataFrame, pd.Series))
            with fs.open(uri, "wb") as f:
                if is_item_df:
                    item.to_csv(f, index=False)
                else:
                    import joblib

                    joblib.dump(item, f)

        if is_dict:
            import concurrent.futures
            
            def _write_key(k, v):
                ext = (
                    "csv"
                    if isinstance(v, (pd.DataFrame, pd.Series))
                    else "joblib"
                )
                uri = self._get_lakefs_uri(context, ext=ext, key=k)
                _write_obj(v, uri)
                if promote_to:
                    uri_promote = uri.replace(f"/{branch}/", f"/{promote_to}/")
                    _write_obj(v, uri_promote)

            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                futures = [executor.submit(_write_key, k, v) for k, v in obj.items()]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result() # raise exceptions if any

            lakefs_uri = self._get_lakefs_uri(context, ext="")[:-1]
        else:
            ext = "csv" if is_df else "joblib"
            lakefs_uri = self._get_lakefs_uri(context, ext=ext)
            _write_obj(obj, lakefs_uri)
            if promote_to:
                uri_promote = lakefs_uri.replace(f"/{branch}/", f"/{promote_to}/")
                _write_obj(obj, uri_promote)

        commit_id = None
        committed = False

        try:
            global _cached_git_commit
            if _cached_git_commit is None:
                import subprocess
                try:
                    _cached_git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
                except Exception:
                    _cached_git_commit = "unknown"
            git_commit = _cached_git_commit

            commit_metadata = {
                "asset": context.asset_key.to_user_string(),
                "type": obj_type,
                "lakefs_uri": lakefs_uri,
                "git_commit_hash": git_commit,
                "dagster_run_id": context.run_id,
            }

            metadata = {
                "lakefs_uri": dg.MetadataValue.text(lakefs_uri),
                "type": obj_type,
                "lakefs_branch": dg.MetadataValue.text(branch),
            }

            if mlflow_run_id:
                commit_metadata["mlflow_run_id"] = str(mlflow_run_id)

            if is_df:
                commit_metadata["rows"] = str(len(obj))
                commit_metadata["columns"] = str(len(obj.columns))
                metadata["rows"] = len(obj)
                metadata["columns"] = len(obj.columns)

            commit_id = commit_lakefs_branch(
                message=f"Update asset {context.asset_key.to_user_string()}",
                metadata=commit_metadata,
                branch=branch,
            )
            
            if promote_to:
                commit_lakefs_branch(
                    message=f"Promoted asset {context.asset_key.to_user_string()} to {promote_to}",
                    metadata=commit_metadata,
                    branch=promote_to,
                )
            committed = commit_id is not None
            metadata["committed"] = committed
            
            # If no new commit was created (no changes), get the current HEAD commit instead
            log_commit_id = commit_id
            if not log_commit_id:
                from challenge.defs.utils.lakefs_helper import get_lakefs_branch_head
                log_commit_id = get_lakefs_branch_head(branch)

            # log this commit ID back to the MLflow run!
            if log_commit_id and mlflow_run_id:
                import mlflow

                asset_name = context.asset_key.path[-1]
                tag_name = "lakefs_model_commit_hash" if "model" in asset_name else "lakefs_data_commit_hash"

                # Resume the specific MLflow run - log commit hash
                with mlflow.start_run(run_id=str(mlflow_run_id)):
                    mlflow.set_tag(tag_name, log_commit_id)

        except BadRequestException as error:
            if "no changes" not in str(error).lower():
                raise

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

        dir_uri = self._get_lakefs_uri(context, ext="")[:-1]

        def _read_obj(uri: str, extension: str) -> Any:
            with fs.open(uri, "rb") as f:
                if extension == "csv":
                    return pd.read_csv(f)
                else:
                    import joblib

                    return joblib.load(f)

        try:
            print(f"DEBUG: Trying to load dict from {dir_uri}/")
            files = fs.ls(dir_uri + "/")
            print(f"DEBUG: ls result: {files}")
            if files:
                result = {}
                config = get_lakefs_config()
                branch = self._get_branch(context)
                
                def _fetch_file(file_info):
                    file_path = (
                        file_info["name"]
                        if isinstance(file_info, dict)
                        else file_info
                    )
                    filename = file_path.split("/")[-1]
                    if "." not in filename:
                        return None
                    k, ext = filename.rsplit(".", 1)

                    if file_path.startswith("lakefs://"):
                        full_uri = file_path
                    elif file_path.startswith(f"{config['repo']}/"):
                        full_uri = f"lakefs://{file_path}"
                    else:
                        clean_path = file_path.lstrip("/")
                        full_uri = (
                            f"lakefs://{config['repo']}/{branch}/{clean_path}"
                        )
                    print(f"DEBUG: Loading file {full_uri}")
                    return k, _read_obj(full_uri, ext)
                
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                    futures = [executor.submit(_fetch_file, fi) for fi in files]
                    for fut in concurrent.futures.as_completed(futures):
                        res = fut.result()
                        if res is not None:
                            k, v = res
                            result[k] = v

                if result:
                    return result
        except Exception as e:
            print(f"DEBUG: ls exception: {e}")
            pass

        csv_uri = self._get_lakefs_uri(context, ext="csv")
        if fs.exists(csv_uri):
            return _read_obj(csv_uri, "csv")

        joblib_uri = self._get_lakefs_uri(context, ext="joblib")
        if fs.exists(joblib_uri):
            return _read_obj(joblib_uri, "joblib")

        raise FileNotFoundError(f"Could not find data for {context.asset_key}")
