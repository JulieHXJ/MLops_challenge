from pathlib import Path
import shutil
import json
import mlflow


API_MODEL_DIR = Path("models/api_artifacts")
API_MODEL_DIR.mkdir(parents=True, exist_ok=True)


def export_api_artifacts(best_runs_by_target):
    feature_columns_by_target = {}
    metrics_by_target = {}
    model_registry = {}

    for target, info in best_runs_by_target.items():
        run_id = info["run_id"]

        model_uri = f"runs:/{run_id}/model"

        target_model_dir = API_MODEL_DIR / f"{target}_model"

        if target_model_dir.exists():
            shutil.rmtree(target_model_dir)

        mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri,
            dst_path=str(target_model_dir.parent),
        )

        downloaded_model_path = target_model_dir.parent / "model"
        downloaded_model_path.rename(target_model_dir)

        feature_columns_by_target[target] = info["feature_columns"]

        metrics_by_target[target] = {
            "mae": info["mae"],
            "rmse": info["rmse"],
            "r2": info["r2"],
        }

        model_registry[target] = {
            "run_id": run_id,
            "model_type": info["model_type"],
            "feature_set_name": info["feature_set_name"],
            "model_path": str(target_model_dir),
        }

    with open(API_MODEL_DIR / "feature_columns_by_target.json", "w") as f:
        json.dump(feature_columns_by_target, f, indent=2)

    with open(API_MODEL_DIR / "metrics_by_target.json", "w") as f:
        json.dump(metrics_by_target, f, indent=2)

    with open(API_MODEL_DIR / "model_registry.json", "w") as f:
        json.dump(model_registry, f, indent=2)