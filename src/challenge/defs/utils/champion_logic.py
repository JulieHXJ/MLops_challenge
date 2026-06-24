"""Champion/challenger logic per target column."""

import mlflow
from mlflow.tracking import MlflowClient
import joblib
from lakefs_spec import LakeFSFileSystem

CHAMPION_EXPERIMENT = "Champion Registry"


def _rmse_key(target: str) -> str:
    """Consistent metric key for per-target CV RMSE."""
    return f"cv_rmse_{target}_mean"

def _r2_key(target: str) -> str:
    """Consistent metric key for per-target CV R2."""
    return f"cv_r2_{target}_mean"

def load_champions(client: MlflowClient) -> dict[str, dict]:
    """
    Load current champions from MLflow tags.

    Returns:
        {
            target_name: {
                "model_name": str,
                "rmse": float,
                "r2": float,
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
                    "r2": float(run.data.metrics.get("r2", float("nan"))),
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

     R2 is tracked alongside for reporting.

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

    for r in experiment_results:
        r2_keys = {k: v for k, v in r["cv_metrics"].items() if "r2" in k}
        print(f"[{r['model_name']}] r2 keys in cv_metrics: {r2_keys}")

    for target in targets:
        metric_key = _rmse_key(target)
        r2_key = _r2_key(target)

        # Find best model for this target in current experiment
        best = min(
            experiment_results,
            key=lambda r: r["cv_metrics"].get(metric_key, float("inf")),
        )

        challenger_rmse = best["cv_metrics"].get(metric_key, float("inf"))
        challenger_r2 = best["cv_metrics"].get(r2_key, float("nan"))
        challenger_model = best["model_name"]
        challenger_run_id = best["run_id"]

        prior = current_champions.get(target)

        if prior is None:
            # No prior champion — crown immediately
            status = "no_prior_champion"
            _log_champion(
                target, challenger_model, challenger_rmse, challenger_r2, challenger_run_id
            )
            _register_model_as_champion(client, challenger_run_id, target)

        elif challenger_rmse < prior["rmse"]:
            # Challenger wins — demote old champion, promote new
            status = "new_champion"
            _demote_champion(client, prior["run_id"])
            _log_champion(
                target, challenger_model, challenger_rmse, challenger_r2, challenger_run_id
            )
            _register_model_as_champion(client, challenger_run_id, target)

        else:
            # Champion holds
            status = "defended"
            _log_challenger(
                target, challenger_model, challenger_rmse, challenger_r2, challenger_run_id, prior
            )
            
            # Check if it's already in the MLflow Model Registry, backfill if missing
            try:
                client.get_model_version_by_alias(f"predict_{target}", "champion")
            except Exception:
                print(f"Backfilling missing MLflow registry entry for {target}")
                _register_model_as_champion(client, prior["run_id"], target)


        current_rmse = challenger_rmse if status != "defended" else prior["rmse"]
        current_r2 = challenger_r2 if status != "defended" else prior["r2"]
        prior_rmse = prior["rmse"] if prior else None
        pct_change = ((current_rmse - prior_rmse) / prior_rmse * 100) if prior_rmse else None

        champion_report[target] = {
            "model_name": challenger_model if status != "defended" else prior["model_name"],
            "run_id": challenger_run_id if status != "defended" else prior["run_id"],
            "rmse": current_rmse,
            "r2": current_r2,
            "status": status,
            "challenger_model": challenger_model,
            "challenger_rmse": challenger_rmse,
            "prior_rmse": prior_rmse,
            "pct_change": pct_change,
        }
        
  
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
    target: str,
    model_name: str,
    rmse: float,
    r2: float,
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
        mlflow.log_metric("r2", r2)


def _demote_champion(client: MlflowClient, run_id: str):
    """Flip the role tag on the old champion run to 'former_champion'."""
    client.set_tag(run_id, "role", "former_champion")


def _log_challenger(
    target: str,
    model_name: str,
    rmse: float,
    r2: float,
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
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("r2_delta", r2 - champion["r2"])


def format_meta(info):
    r2_display = f"{info['r2']:.7f}" if isinstance(info["r2"], float) else "n/a"
    base = f"{info['model_name']} (rmse={info['rmse']:.7f}, r2={r2_display})"
    if info.get("pct_change") is not None:
        base += f" [change: {info['pct_change']:+.5f}%]"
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
