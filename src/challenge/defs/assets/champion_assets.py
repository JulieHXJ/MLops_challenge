# champion_assets.py
import dagster as dg
from mlflow.tracking import MlflowClient
from challenge.defs.utils.champion_logic import update_champions
from challenge.defs.utils.config import experiment


def create_champion_assets(experiment_cfg: dict):
    model_names = list(experiment_cfg.keys())
    targets = list(experiment_cfg.values())[0]["targets"]  # same targets across models

    @dg.asset(
        name="champion_selector",
        group_name="target_wise_champions",
        deps=[f"{mn}_model_metrics" for mn in model_names],
        io_manager_key="lakefs_io_manager"
    )
    def champion_selector(context: dg.AssetExecutionContext):
        """Compare all models per target, crown champion per target."""
        from challenge.defs.utils.lakefs_helper import get_lakefs_config
        from lakefs_spec import LakeFSFileSystem
        import joblib
        import concurrent.futures

        client = MlflowClient()
        config = get_lakefs_config()
        fs = LakeFSFileSystem(
            host=config["endpoint"],
            username=config["access_key_id"],
            password=config["secret_access_key"],
        )

        # Fetch all runs once instead of sequentially inside the loop!
        exp_id = client.get_experiment_by_name("Model Training and Evaluation").experiment_id
        all_runs = client.search_runs(
            experiment_ids=[exp_id],
            max_results=2000,
            order_by=["start_time DESC"],
        )
        
        # Build map of branch -> latest run_id
        latest_runs_by_branch = {}
        for r in all_runs:
            branch = r.data.tags.get("lakefs_branch")
            if branch and branch not in latest_runs_by_branch:
                latest_runs_by_branch[branch] = r.info.run_id

        # Concurrently fetch cv_metrics from LakeFS
        def fetch_metrics(mn):
            # We fetch from the dev branch since we promoted them there
            uri = f"lakefs://{config['repo']}/dev/processed/{mn}_model_metrics/cv_metrics.joblib"
            try:
                with fs.open(uri, "rb") as f:
                    cv_metrics = joblib.load(f)
                return mn, cv_metrics
            except Exception as e:
                print(f"DEBUG: Failed to load metrics for {mn}: {e}")
                return mn, {}

        # Build experiment_results list concurrently
        experiment_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            future_to_mn = {executor.submit(fetch_metrics, mn): mn for mn in model_names}
            for fut in concurrent.futures.as_completed(future_to_mn):
                mn = future_to_mn[fut]
                try:
                    mn, cv_metrics = fut.result()
                except Exception as e:
                    print(f"DEBUG: Exception in thread for {mn}: {e}")
                    cv_metrics = {}
                
                run_id = latest_runs_by_branch.get(mn)
                experiment_results.append({
                    "model_name": mn,
                    "run_id": run_id,
                    "cv_metrics": cv_metrics,
                })

        champion_report = update_champions(client, experiment_results, targets)

        # Surface champion report in Dagster asset metadata
        context.add_output_metadata({
            target: f"{info['model_name']} (rmse={info['rmse']:.4f}) [{info['status']}]"
            for target, info in champion_report.items()
        })

        return champion_report

    return [champion_selector]


CHAMPION_ASSETS = create_champion_assets(experiment)