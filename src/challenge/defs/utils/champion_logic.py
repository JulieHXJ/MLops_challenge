"""Champion/challenger logic per target column."""
import os
import numpy as np
import mlflow
import shutil
from mlflow.tracking import MlflowClient
import joblib
from lakefs_spec import LakeFSFileSystem
from challenge.defs.utils.champion_model_registry import register_champion_model


# Add improvement threshold to prevent CV noise from changing champions.
MIN_REL_IMPROVEMENT = 0.005  # 0.5%
MIN_ABS_IMPROVEMENT = 1e-8
PRIMARY_METRIC = "nrmse"

CHAMPION_EXPERIMENT = "Champion Registry" # branch only for champion experimenting 
ACCEPTED_MODEL_BRANCH = "dev"


def is_better(new_rmse: float, old_rmse: float) -> bool:
    new_score = _safe_float(new_rmse)
    old_score = _safe_float(old_rmse)

    if new_score is None or old_score is None:
        return False

    abs_improvement = old_score - new_score
    rel_improvement = abs_improvement / max(abs(old_score), 1e-12)

    return (
        abs_improvement > MIN_ABS_IMPROVEMENT
        and rel_improvement >= MIN_REL_IMPROVEMENT
    )

def _safe_float(value):
    """Convert metric value to float if valid, otherwise return None."""
    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    return value

def _extract_target_metrics(cv_metrics: dict, target: str) -> dict:
    """Extract target-wise metrics from cv_metrics for champion registry."""
    return {
        "rmse": _safe_float(cv_metrics.get(f"cv_rmse_{target}_mean")),
        "rmse_std": _safe_float(cv_metrics.get(f"cv_rmse_{target}_std")),
        "mae": _safe_float(cv_metrics.get(f"cv_mae_{target}_mean")),
        "mae_std": _safe_float(cv_metrics.get(f"cv_mae_{target}_std")),
        "r2": _safe_float(cv_metrics.get(f"cv_r2_{target}_mean")),
        "r2_std": _safe_float(cv_metrics.get(f"cv_r2_{target}_std")),
        "nrmse": _safe_float(cv_metrics.get(f"cv_nrmse_{target}_mean")),
        "nrmse_std": _safe_float(cv_metrics.get(f"cv_nrmse_{target}_std")),
    }

def _set_tags_clean(tags: dict):
    """Set MLflow tags while skipping None values."""
    clean_tags = {
        key: str(value)
        for key, value in tags.items()
        if value is not None
    }

    if clean_tags:
        mlflow.set_tags(clean_tags)


def _log_metrics_clean(metrics: dict):
    """Log only valid numeric metrics to MLflow."""
    for key, value in metrics.items():
        value = _safe_float(value)
        if value is not None:
            mlflow.log_metric(key, value)

def _tag_champion_registration(
    client: MlflowClient,
    run_id: str,
    registration_info: dict,
) -> None:
    """Attach MLflow Model Registry info back to the Champion Registry run."""
    if not registration_info:
        return

    for key, value in registration_info.items():
        if value is not None:
            client.set_tag(run_id, key, str(value))

def promote_model_artifacts_to_dev(
    fs: LakeFSFileSystem,
    repo: str,
    model_name: str,
) -> None:
    """Copy accepted challenger model artifacts from experiment branch to dev."""

    source_dir = (
        f"lakefs://{repo}/{model_name}/processed/{model_name}_model"
    )

    target_dir = (
        f"lakefs://{repo}/{ACCEPTED_MODEL_BRANCH}/processed/{model_name}_model"
    )

    files = fs.ls(source_dir)

    for file_info in files:
        if file_info.get("type") != "file":
            continue

        file_name = os.path.basename(file_info["name"])

        source_uri = f"{source_dir}/{file_name}"
        target_uri = f"{target_dir}/{file_name}"

        with fs.open(source_uri, "rb") as src:
            with fs.open(target_uri, "wb") as dst:
                shutil.copyfileobj(src, dst)

    print(
        f"Promoted model artifacts for {model_name} "
        f"from branch {model_name} to {ACCEPTED_MODEL_BRANCH}."
    )




def load_champions(client: MlflowClient) -> dict[str, dict]:
    """Load current champions from the Champion Registry experiment."""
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

            if not target or target in champions:
                continue

            nrmse = _safe_float(run.data.metrics.get("nrmse"))

            if nrmse is None:
                continue
                
            champions[target] = {
                "model_name": run.data.tags.get("model_name"),
                "nrmse": nrmse,
                "nrmse_std": _safe_float(run.data.metrics.get("nrmse_std")),
                "rmse": _safe_float(run.data.metrics.get("rmse")),
                "rmse_std": _safe_float(run.data.metrics.get("rmse_std")),
                "mae": _safe_float(run.data.metrics.get("mae")),
                "mae_std": _safe_float(run.data.metrics.get("mae_std")),
                "r2": _safe_float(run.data.metrics.get("r2")),
                "r2_std": _safe_float(run.data.metrics.get("r2_std")),
                "registry_run_id": run.info.run_id,
                "source_run_id": run.data.tags.get("source_run_id"),
                # Old accepted champion artifact is assumed to be in dev.
                "artifact_branch": run.data.tags.get(
                    "artifact_branch",
                    ACCEPTED_MODEL_BRANCH,
                ),
                "registered_model_name": run.data.tags.get(
                    "registered_model_name"
                ),
                "registered_model_version": run.data.tags.get(
                    "registered_model_version"
                ),
                "model_uri": run.data.tags.get("model_uri"),
            }


    except Exception as e:
        print(f"Warning: could not load champions: {e}")

    return champions


def update_champions(
    client: MlflowClient,
    experiment_results: list[dict],  # [{model_name, run_id, cv_metrics}, ...]
    targets: list[str],
    cfgs: dict,
    fs: LakeFSFileSystem,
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

    
    for target in targets:
        candidates = []

        for result in experiment_results:
            metrics = _extract_target_metrics(result.get("cv_metrics", {}), target)

            if metrics[PRIMARY_METRIC] is None:
                continue

            candidates.append(
                {
                    "model_name": result["model_name"],
                    "source_run_id": result.get("run_id"),
                    "metrics": metrics,
                }
            )

        if not candidates:
            champion_report[target] = {
                "model_name": None,
                "status": "no_valid_challenger",
            }
            continue

        best = min(candidates, key=lambda c: c["metrics"][PRIMARY_METRIC])
        challenger_model = best["model_name"]
        challenger_source_run_id = best["source_run_id"]
        challenger_metrics = best["metrics"]
        challenger_nrmse = challenger_metrics[PRIMARY_METRIC]

        prior = current_champions.get(target)

        if prior is None:
            # No prior champion — crown immediately
            status = "no_prior_champion"
            promote_model_artifacts_to_dev(
                fs=fs,
                repo=cfgs["repo"],
                model_name=challenger_model,
            )

            champion_artifact_branch = ACCEPTED_MODEL_BRANCH

            registry_run_id = _log_champion(
                target=target,
                model_name=challenger_model,
                source_run_id=challenger_source_run_id,
                metrics=challenger_metrics,
                artifact_branch=champion_artifact_branch,
            )

            champion_model = challenger_model
            champion_source_run_id = challenger_source_run_id
            champion_registry_run_id = registry_run_id
            champion_metrics = challenger_metrics

        elif is_better(challenger_nrmse, prior[PRIMARY_METRIC]):
            status = "new_champion"
            _demote_champion(client, prior["registry_run_id"])
            promote_model_artifacts_to_dev(
                fs=fs,
                repo=cfgs["repo"],
                model_name=challenger_model,
            )

            champion_artifact_branch = ACCEPTED_MODEL_BRANCH

            registry_run_id = _log_champion(
                target=target,
                model_name=challenger_model,
                source_run_id=challenger_source_run_id,
                metrics=challenger_metrics,
                artifact_branch=champion_artifact_branch,
            )

            champion_model = challenger_model
            champion_source_run_id = challenger_source_run_id
            champion_registry_run_id = registry_run_id
            champion_metrics = challenger_metrics

        else:
            status = "defended"
            _log_challenger(
                target=target,
                model_name=challenger_model,
                source_run_id=challenger_source_run_id,
                challenger_metrics=challenger_metrics,
                champion=prior,
            )

            champion_model = prior["model_name"]
            champion_source_run_id = prior["source_run_id"]
            champion_registry_run_id = prior["registry_run_id"]
            champion_metrics = prior
            champion_artifact_branch = prior.get("artifact_branch", ACCEPTED_MODEL_BRANCH)

        # register model
        registration_info = None
        should_register = status in {"no_prior_champion", "new_champion"}

        if status == "defended" and not prior.get("registered_model_name"):
            should_register = True

        if should_register:
            registration_info = register_champion_model(
                client=client,
                fs=fs,
                repo=cfgs["repo"],
                target=target,
                model_name=champion_model,
                artifact_branch=champion_artifact_branch,
                registry_run_id=champion_registry_run_id,
                registered_model_prefix=cfgs["registered_model_prefix"],
                alias="champion",
            )

            _tag_champion_registration(
                client=client,
                run_id=champion_registry_run_id,
                registration_info=registration_info,
            )


        prior_nrmse = prior[PRIMARY_METRIC] if prior else None
        current_nrmse = champion_metrics[PRIMARY_METRIC]
        pct_change = ((current_nrmse - prior_nrmse) / prior_nrmse * 100) if prior_nrmse else None

        champion_report[target] = {
            "model_name": champion_model,
            "source_run_id": champion_source_run_id,
            "registry_run_id": champion_registry_run_id,
            "artifact_branch": champion_artifact_branch,
            "nrmse": current_nrmse,
            "nrmse_std": champion_metrics.get("nrmse_std"),
            "rmse": champion_metrics.get("rmse"),
            "rmse_std": champion_metrics.get("rmse_std"),
            "mae": champion_metrics.get("mae"),
            "mae_std": champion_metrics.get("mae_std"),
            "r2": champion_metrics.get("r2"),
            "r2_std": champion_metrics.get("r2_std"),
            "status": status,
            "challenger_model": challenger_model,
            "challenger_nrmse": challenger_nrmse,
            "prior_nrmse": prior_nrmse,
            "pct_change": pct_change,
            "registration": registration_info,
        }
            
    output_dict = {"champion_report": champion_report}

    for target, info in champion_report.items():
        champion_mn = info["model_name"]

        if champion_mn is None:
            continue

        artifact_branch = info.get("artifact_branch", ACCEPTED_MODEL_BRANCH)

        source_uri = (
            f"lakefs://{cfgs['repo']}/{artifact_branch}/processed/{champion_mn}_model/model.joblib"
        )

        features_uri = (
            f"lakefs://{cfgs['repo']}/{artifact_branch}/processed/{champion_mn}_model/feature_names.joblib"
        )
        
        try:
            with fs.open(source_uri, "rb") as f:
                model_obj = joblib.load(f)
                
            with fs.open(features_uri, "rb") as f:
                features_obj = joblib.load(f)
                    
            output_dict[f"{target}"] = model_obj
            output_dict[f"{target}_features"] = features_obj
        except Exception as e:
            print(
                f"Failed to read champion model/features for {target}. "
                f"model={champion_mn}, branch={artifact_branch}: {e}"
            )
            
    return output_dict


def _log_champion(
    target: str,
    model_name: str,
    source_run_id: str | None,
    metrics: dict,
    artifact_branch: str,
):
    """Write a champion entry to the Champion Registry experiment."""
    with mlflow.start_run(run_name=f"champion_{target}") as run:
        _set_tags_clean({
            "role": "champion",
            "target": target,
            "model_name": model_name,
            "source_run_id": source_run_id,
            "primary_metric": PRIMARY_METRIC,
            "artifact_branch": artifact_branch,
        })

        _log_metrics_clean(
            {
                "rmse": metrics.get("rmse"),
                "rmse_std": metrics.get("rmse_std"),
                "mae": metrics.get("mae"),
                "mae_std": metrics.get("mae_std"),
                "r2": metrics.get("r2"),
                "r2_std": metrics.get("r2_std"),
                "nrmse": metrics.get("nrmse"),
                "nrmse_std": metrics.get("nrmse_std"),
            }
        )
    return run.info.run_id


def _demote_champion(client: MlflowClient, run_id: str):
    """Flip the role tag on the old champion run to 'former_champion'."""
    client.set_tag(run_id, "role", "former_champion")


def _log_challenger(
    target: str,
    model_name: str,
    source_run_id: str | None,
    challenger_metrics: dict,
    champion: dict,
):
    """Log a losing challenger for audit trail."""

    challenger_score = challenger_metrics.get(PRIMARY_METRIC)
    champion_score = champion.get(PRIMARY_METRIC)

    metric_delta = challenger_score - champion_score
    metric_pct_change = (
        metric_delta / max(abs(champion_score), 1e-12) * 100
    )

    with mlflow.start_run(run_name=f"challenger_{target}"):
        _set_tags_clean(
            {
                "role": "challenger",
                "target": target,
                "model_name": model_name,
                "source_run_id": source_run_id,
                "champion_model": champion.get("model_name"),
                "champion_run_id": champion.get("run_id"),
                "primary_metric": PRIMARY_METRIC,
            }
        )

        _log_metrics_clean(
            {
                "rmse": challenger_metrics.get("rmse"),
                "rmse_std": challenger_metrics.get("rmse_std"),
                "mae": challenger_metrics.get("mae"),
                "mae_std": challenger_metrics.get("mae_std"),
                "r2": challenger_metrics.get("r2"),
                "r2_std": challenger_metrics.get("r2_std"),
                "nrmse": challenger_metrics.get("nrmse"),
                "nrmse_std": challenger_metrics.get("nrmse_std"),
                "nrmse": challenger_metrics.get("nrmse"),
                "nrmse_std": challenger_metrics.get("nrmse_std"),
                f"{PRIMARY_METRIC}_delta": metric_delta,
                f"{PRIMARY_METRIC}_pct_change": metric_pct_change,
            }
        )


def format_meta(info):
    if info.get("model_name") is None:
        return f"No valid challenger [{info['status']}]"

    base = f"{info['model_name']} (nrmse={info['nrmse']:.6g}"

    if info.get("rmse") is not None:
        base += f", rmse={info['rmse']:.6g}"

    if info.get("r2") is not None:
        base += f", r2={info['r2']:.4g}"

    if info.get("mae") is not None:
        base += f", mae={info['mae']:.6g}"

    base += ")"

    if info.get("pct_change") is not None:
        base += f" [champion nrmse change: {info['pct_change']:+.2f}%]"

    if info.get("challenger_nrmse") is not None:
        base += f" [challenger nrmse={info['challenger_nrmse']:.4g}]"

    # registration info
    registration = info.get("registration")

    if registration:
        base += (
            f" [registered={registration['registered_model_name']}"
            f" v{registration['registered_model_version']}"
            f" @{registration['alias']}]"
        )


    return f"{base} [{info['status']}]"
