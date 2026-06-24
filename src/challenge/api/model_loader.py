import os
from functools import lru_cache
from typing import Dict

import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

from challenge.defs.utils.config import TARGETS
from challenge.defs.utils.lakefs_helper import get_lakefs_config
from dotenv import load_dotenv, find_dotenv

def configure_mlflow_tracking():
    load_dotenv(find_dotenv())
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

def build_model_uri(target: str, alias: str = "champion") -> str:
    cfg = get_lakefs_config()
    registered_model_prefix = cfg["registered_model_prefix"]
    model_name = f"{registered_model_prefix}_{target}"

    return f"models:/{model_name}@{alias}"

@lru_cache(maxsize=4)
def load_champion_models_cached(
    alias: str = "champion",
) -> Dict[str, mlflow.pyfunc.PyFuncModel]:
    """
    Load all target-wise champion models from MLflow Model Registry once per API process.
    """

    # Set MLflow tracking URI
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    
    models = {}

    for target in TARGETS:
        model_uri = build_model_uri(target, alias=alias)

        try:
            models[target] = mlflow.pyfunc.load_model(model_uri)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load champion model for target={target} "
                f"from URI={model_uri}. "
                f"Make sure champion_selector has registered this model "
                f"and alias '{alias}' exists."
            ) from exc

    return models



def get_loaded_model_uris(
    targets: list[str] = TARGETS,
    alias: str = "champion",
) -> dict[str, str]:
    """Return model URIs for debugging / health checks."""
    return {
        target: build_model_uri(target, alias=alias)
        for target in targets
    }



def get_champion_model_info(
    targets: list[str] = TARGETS,
    alias: str = "champion",
) -> dict[str, dict[str, str]]:
    configure_mlflow_tracking()

    client = MlflowClient()
    cfg = get_lakefs_config()
    registered_model_prefix = cfg["registered_model_prefix"]

    info = {}

    for target in targets:
        registered_model_name = f"{registered_model_prefix}_{target}"
        model_uri = f"models:/{registered_model_name}@{alias}"

        try:
            mv = client.get_model_version_by_alias(
                registered_model_name,
                alias,
            )
            model_version = mv.version
        except Exception:
            model_version = None

        info[target] = {
            "registered_model_name": registered_model_name,
            "model_version": model_version,
            "model_alias": alias,
            "model_uri": model_uri,
        }

    return info


def load_champion_models(
    targets: list[str] = TARGETS,
    alias: str = "champion",
) -> Dict[str, mlflow.pyfunc.PyFuncModel]:
    
    configure_mlflow_tracking()
    all_models = load_champion_models_cached(alias=alias)

    missing_targets = [target for target in targets if target  not in all_models]
    if missing_targets:
        raise KeyError(f"Request targets are not loaded: {missing_targets}.")
    
    return {
        target: all_models[target]
        for target in targets
    }



