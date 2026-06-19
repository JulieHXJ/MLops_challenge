import os
from typing import Dict

import mlflow
import mlflow.pyfunc
from challenge.defs.utils.config import TARGETS, REGISTERED_MODEL_PREFIX

def build_model_uri(target: str, alias: str = "champion") -> str:
    model_name = f"{REGISTERED_MODEL_PREFIX}_{target}"
    return f"models:/{model_name}@{alias}"

def load_champion_models(
    targets: list[str] = TARGETS,
    alias: str = "champion",
) -> Dict[str, mlflow.pyfunc.PyFuncModel]:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    models = {}

    for target in targets:
        model_uri = build_model_uri(target, alias=alias)

        try:
            models[target] = mlflow.pyfunc.load_model(model_uri)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model for target={target} from {model_uri}. "
            ) from exc

    return models



