
"""
register model per target whick will return only the target result
"""

import os
import shutil
import tempfile

import joblib
import pandas as pd
import mlflow
import mlflow.pyfunc

from mlflow.tracking import MlflowClient
from lakefs_spec import LakeFSFileSystem

class TargetChampionPyFunc(mlflow.pyfunc.PythonModel):
    """
    Wrap a multi-output model as a target-specific MLflow pyfunc model.

    The original model predicts all targets.
    This wrapper returns only the selected target.
    """

    def __init__(self, target: str):
        self.target = target

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model"])
        self.transformer = joblib.load(context.artifacts["transformer"])
        self.feature_names = joblib.load(context.artifacts["feature_names"])
        self.target_names = joblib.load(context.artifacts["target_names"])

    def predict(self, context, model_input):
        """fit for both multioutput and single output model"""
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)
        
        X_transformed = self.transformer.transform(model_input)
        
        X_processed = pd.DataFrame(
            X_transformed,
            columns=self.transformer.get_feature_names_out(),
            index=model_input.index,
        )

        X_processed = X_processed[self.feature_names]

        y_pred = self.model.predict(X_processed)

        if y_pred.ndim == 1:
            return pd.DataFrame(
                {self.target: y_pred},
                index=model_input.index,
            )

        target_index = self.target_names.index(self.target)

        return pd.DataFrame(
            {self.target: y_pred[:, target_index]},
            index=model_input.index,
        )
    
    
def _copy_lakefs_file_to_local(
    fs: LakeFSFileSystem,
    source_uri: str,
    local_path: str,
) -> None:
    """Copy one file from LakeFS URI to a local path. Because MLflow log_model() works most reliably with local artifact paths."""
    with fs.open(source_uri, "rb") as src:
        with open(local_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

def _get_latest_version(
    client: MlflowClient,
    registered_model_name: str,
) -> str:
    """Fallback helper to find latest model version after registration."""
    versions = client.search_model_versions(
        f"name = '{registered_model_name}'"
    )

    if not versions:
        raise RuntimeError(
            f"No model versions found for registered model: "
            f"{registered_model_name}"
        )

    latest_version = sorted(
        versions,
        key=lambda v: int(v.version),
        reverse=True,
    )[0]

    return str(latest_version.version)





def register_champion_model(
    client: MlflowClient,
    fs: LakeFSFileSystem,
    repo: str,
    target: str,
    model_name: str,
    artifact_branch: str,
    registry_run_id: str,
    registered_model_prefix: str,
    alias: str = "champion",
) -> dict:
    """
    Register the accepted champion model for one target into MLflow Model Registry. Function is called by champion_logic.py

    This function:
    1. Reads model.joblib and feature_names.joblib from LakeFS.
    2. Wraps the model as a target-specific pyfunc model.
    3. Registers it as <registered_model_prefix>_<target>.
    4. Sets the model alias, usually @champion.
    """
    registered_model_name = f"{registered_model_prefix}_{target}"
    
    artifact_base_uri = (
        f"lakefs://{repo}/{artifact_branch}/processed/{model_name}_model"
    )

    model_uri = f"{artifact_base_uri}/model.joblib"
    transformer_uri = f"{artifact_base_uri}/transformer.joblib"
    feature_names_uri = f"{artifact_base_uri}/feature_names.joblib"
    target_names_uri = f"{artifact_base_uri}/target_names.joblib"


    with tempfile.TemporaryDirectory() as tmpdir:

        # copy Copy model artifacts to local temp folder
        local_model_path = os.path.join(tmpdir, "model.joblib")
        local_transformer_path = os.path.join(tmpdir, "transformer.joblib")
        local_feature_names_path = os.path.join(tmpdir, "feature_names.joblib")
        local_target_names_path = os.path.join(tmpdir, "target_names.joblib")

        _copy_lakefs_file_to_local(
            fs=fs,
            source_uri=model_uri,
            local_path=local_model_path,
        )

        _copy_lakefs_file_to_local(
            fs=fs,
            source_uri=transformer_uri,
            local_path=local_transformer_path,
        )

        _copy_lakefs_file_to_local(
            fs=fs,
            source_uri=feature_names_uri,
            local_path=local_feature_names_path,
        )

        _copy_lakefs_file_to_local(
            fs=fs,
            source_uri=target_names_uri,
            local_path=local_target_names_path,
        )

        # Log the pyfunc model under the champion registry run.
        with mlflow.start_run(run_id=registry_run_id):
            model_info = mlflow.pyfunc.log_model(
                artifact_path=f"registered_{target}",

                # It makes a multi-output model return only one target.
                python_model=TargetChampionPyFunc(target=target),
                artifacts={
                    "model": local_model_path,
                    "transformer": local_transformer_path,
                    "feature_names": local_feature_names_path,
                    "target_names": local_target_names_path,
                },
                registered_model_name=registered_model_name, # creates a new version in MLflow Model Registry.
            )

        # get the newly registered version directly from MLflow.
        version = getattr(model_info, "registered_model_version", None)
        if version is None:
            version = _get_latest_version(
                client=client,
                registered_model_name=registered_model_name,
            )
        version = str(version)



        # Set alias to allow API to load the current champion without knowing
        client.set_registered_model_alias(
            name=registered_model_name,
            alias=alias,
            version=version,
        )

        # add tags for traceability
        client.set_model_version_tag(
            name=registered_model_name,
            version=version,
            key="target",
            value=target,
        )

        client.set_model_version_tag(
            name=registered_model_name,
            version=version,
            key="source_model_name",
            value=model_name,
        )

        client.set_model_version_tag(
            name=registered_model_name,
            version=version,
            key="artifact_branch",
            value=artifact_branch,
        )

        client.set_model_version_tag(
            name=registered_model_name,
            version=version,
            key="champion_registry_run_id",
            value=registry_run_id,
        )

    return {
        "registered_model_name": registered_model_name,
        "registered_model_version": version,
        "alias": alias,
        "model_uri": f"models:/{registered_model_name}@{alias}",
    }
