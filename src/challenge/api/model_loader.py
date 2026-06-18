import joblib
import json
from pathlib import Path
from challenge.defs.utils.config import TARGETS


# load 10 model from mlflow, one for each target


MODEL_DIR = Path("models")

def load_api_artifacts():
    with open(MODEL_DIR / "feature_columns_by_target.json") as f:
        feature_columns_by_target = json.load(f)

    with open(MODEL_DIR / "metrics_by_target.json") as f:
        metrics_by_target = json.load(f)

    with open(MODEL_DIR / "model_registry.json") as f:
        model_registry = json.load(f)

    models = {}

    for target in feature_columns_by_target:
        models[target] = mlflow.pyfunc.load_model(
            str(MODEL_DIR / f"{target}_model")
        )

    return models, feature_columns_by_target, metrics_by_target, model_registry



