"""Champion/challenger logic per target column."""

import mlflow
from mlflow.tracking import MlflowClient
import joblib
from lakefs_spec import LakeFSFileSystem

CHAMPION_EXPERIMENT = "Champion Registry"


def _rmse_key(target: str) -> str:
    """Consistent metric key for per-target CV RMSE."""
    return f"cv_rmse_{target}_mean"


def load_champions(client: MlflowClient) -> dict[str, dict]:
    """
    Load current champions from MLflow tags.

    Returns:
        {
            target_name: {
                "model_name": str,
                "rmse": float,
                "run_id": str,
            },
            ...
        }
    """
    champions = {}

    try:
        experiment = client.get_experiment_by_name(CHAMPION_EXPERIMENT)
        if experiment is None:
            return champions

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.role = 'champion'",
            order_by=["start_time DESC"],
        )

        for run in runs:
            target = run.data.tags.get("target")
            if target and target not in champions:  # latest run per target wins
                champions[target] = {
                    "model_name": run.data.tags["model_name"],
                    "rmse": float(run.data.metrics["rmse"]),
                    "run_id": run.info.run_id,
                }

    except Exception as e:
        print(f"Warning: could not load champions: {e}")

    return champions


def update_champions(
    client: MlflowClient,
    experiment_results: list[dict],  # [{model_name, run_id, cv_metrics}, ...]
    targets: list[str],
    config: dict,
    lakefs_fs: LakeFSFileSystem,
) -> dict[str, dict]:
    """
    For each target, find the best model in this experiment,
    compare to stored champion, promote if better.

    Args:
        experiment_results: list of dicts, one per model, with keys:
            - model_name: str
            - run_id:     str
            - cv_metrics: dict  (contains cv_rmse_<target>_mean keys)
        targets: list of target column names

    Returns:
        champion_report: {target: {model_name, rmse, status}}
            status is one of: "new_champion", "defended", "no_prior_champion"
    """
    mlflow.set_experiment(CHAMPION_EXPERIMENT)
    current_champions = load_champions(client)
    champion_report = {}

    for target in targets:
        metric_key = _rmse_key(target)

        # Find best model for this target in current experiment
        best = min(
            experiment_results,
            key=lambda r: r["cv_metrics"].get(metric_key, float("inf")),
        )
        challenger_rmse = best["cv_metrics"].get(metric_key, float("inf"))
        challenger_model = best["model_name"]
        challenger_run_id = best["run_id"]

        prior = current_champions.get(target)

        if prior is None:
            # No prior champion — crown immediately
            status = "no_prior_champion"
            _log_champion(
                client, target, challenger_model, challenger_rmse, challenger_run_id
            )
            _register_model_as_champion(client, challenger_run_id, target)

        elif challenger_rmse < prior["rmse"]:
            # Challenger wins — demote old champion, promote new
            status = "new_champion"
            _demote_champion(client, prior["run_id"], target)
            _log_champion(
                client, target, challenger_model, challenger_rmse, challenger_run_id
            )
            _register_model_as_champion(client, challenger_run_id, target)

        else:
            # Champion holds
            status = "defended"
            _log_challenger(
                client, target, challenger_model, challenger_rmse, challenger_run_id, prior
            )
            
            # Check if it's already in the MLflow Model Registry, backfill if missing
            try:
                client.get_model_version_by_alias(f"predict_{target}", "champion")
            except Exception:
                print(f"Backfilling missing MLflow registry entry for {target}")
                _register_model_as_champion(client, prior["run_id"], target)

        current_rmse = challenger_rmse if status != "defended" else prior["rmse"]
        prior_rmse = prior["rmse"] if prior else None
        pct_change = ((current_rmse - prior_rmse) / prior_rmse * 100) if prior_rmse else None

        champion_report[target] = {
            "model_name": challenger_model if status != "defended" else prior["model_name"],
            "run_id": challenger_run_id if status != "defended" else prior["run_id"],
            "rmse": current_rmse,
            "status": status,
            "challenger_model": challenger_model,
            "challenger_rmse": challenger_rmse,
            "prior_rmse": prior_rmse,
            "pct_change": pct_change,
        }

        print(
            f"[{target}] {status.upper()} → "
            f"champion: {champion_report[target]['model_name']} "
            f"(rmse={champion_report[target]['rmse']:.4f})"
            + (f" | challenger: {challenger_model} (rmse={challenger_rmse:.4f})" if status == "defended" else "")
        )
    output_dict = {
            "champion_report": champion_report
        }
    
    for target, info in champion_report.items():
            champion_mn = info["model_name"]
            champ_run_id = info.get("run_id")
            
            ref = "dev"
            if champ_run_id:
                try:
                    run = client.get_run(champ_run_id)
                    commit_hash = run.data.tags.get("lakefs_model_commit_hash")
                    if commit_hash:
                        ref = commit_hash
                except Exception as e:
                    print(f"Warning: could not load champions: {e}")

            source_uri = f"lakefs://{config['repo']}/{ref}/processed/{champion_mn}_model_metrics/model.joblib"
            features_uri = f"lakefs://{config['repo']}/{ref}/processed/{champion_mn}_model_metrics/feature_names.joblib"
            
            try:
                with lakefs_fs.open(source_uri, "rb") as f:
                    model_obj = joblib.load(f)
                    
                with lakefs_fs.open(features_uri, "rb") as f:
                    features_obj = joblib.load(f)
                         
                output_dict[f"{target}"] = model_obj
                output_dict[f"{target}_features"] = features_obj
            except Exception as e:
                print(f"Failed to read champion model/features for {target} at ref {ref}: {e}")
    return output_dict


def _log_champion(
    client: MlflowClient,
    target: str,
    model_name: str,
    rmse: float,
    source_run_id: str,
):
    """Write a champion entry to the Champion Registry experiment."""
    with mlflow.start_run(run_name=f"champion_{target}"):
        mlflow.set_tags({
            "role": "champion",
            "target": target,
            "model_name": model_name,
            "source_run_id": source_run_id,
        })
        mlflow.log_metric("rmse", rmse)


def _demote_champion(client: MlflowClient, run_id: str, target: str):
    """Flip the role tag on the old champion run to 'former_champion'."""
    client.set_tag(run_id, "role", "former_champion")


def _log_challenger(
    client: MlflowClient,
    target: str,
    model_name: str,
    rmse: float,
    source_run_id: str,
    champion: dict,
):
    """Log a losing challenger for audit trail."""
    with mlflow.start_run(run_name=f"challenger_{target}"):
        mlflow.set_tags({
            "role": "challenger",
            "target": target,
            "model_name": model_name,
            "source_run_id": source_run_id,
            "champion_model": champion["model_name"],
            "champion_run_id": champion["run_id"],
        })
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("rmse_delta", rmse - champion["rmse"])  # positive = worse than champion


def format_meta(info):
    base = f"{info['model_name']} (rmse={info['rmse']:.4f})"
    if info.get('pct_change') is not None:
        base += f" [change: {info['pct_change']:+.2f}%]"
    return f"{base} [{info['status']}]"


def _register_model_as_champion(client: MlflowClient, run_id: str, target: str):
    """Registers the model from the winning run into the MLflow Model Registry."""
    # We name the registered model based on the target it predicts
    registered_model_name = f"predict_{target}"
    model_uri = f"runs:/{run_id}/model"
    
    try:
        # Register a new version of this model in the registry
        mv = mlflow.register_model(model_uri, registered_model_name)
        
        # Give this specific version the 'champion' alias
        client.set_registered_model_alias(registered_model_name, "champion", mv.version)
        print(f"Successfully registered {registered_model_name} v{mv.version} as the new Champion!")
        
    except Exception as e:
        print(f"Failed to register model in MLflow Registry: {e}")
