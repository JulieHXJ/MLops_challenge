# champion_assets.py
import dagster as dg
from mlflow.tracking import MlflowClient
from challenge.defs.utils.champion_logic import update_champions, format_meta
from challenge.defs.utils.config import experiment
from challenge.defs.utils.lakefs_helper import get_lakefs_config
from lakefs_spec import LakeFSFileSystem
import joblib
import concurrent.futures



def create_champion_assets(experiment_cfg: dict):
    model_names = list(experiment_cfg.keys())
    targets = list(experiment_cfg.values())[0]["targets"]  # same targets across models

    @dg.asset(
        name="champion_selector",
        group_name="target_wise_champions",
        deps=[f"{mn}_model" for mn in model_names],
        io_manager_key="lakefs_io_manager"
    )
    def champion_selector(context: dg.AssetExecutionContext):
        """Compare all models per target, crown champion per target."""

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
            run_role = r.data.tags.get("run_role")

            if (
                branch
                and run_role == "model_training_parent"
                and branch not in latest_runs_by_branch
            ):
                latest_runs_by_branch[branch] = r.info.run_id

        # Concurrently fetch cv_metrics from LakeFS
        def fetch_metrics(mn):
            # We fetch from the dev branch since we promoted them there
            uri = f"lakefs://{config['repo']}/{mn}/processed/{mn}_model/cv_metrics.joblib"
            try:
                with fs.open(uri, "rb") as f:
                    cv_metrics = joblib.load(f)

                if not cv_metrics:
                    raise ValueError(f"Empty cv_metrics for {mn}")
                
                # debugging
                nrmse_keys = [
                    key
                    for key in cv_metrics.keys()
                    if "nrmse" in key
                ]
                print(f"\n===== {mn} challenger cv_metrics keys =====")
                print("Read challenger metrics from:", uri)
                print("Has nrmse keys:", nrmse_keys[:20])

                return mn, cv_metrics, None

            except Exception as e:
                return mn, None, str(e)

        # Build experiment_results list concurrently
        experiment_results = []
        skipped_models = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            future_to_mn = {
                executor.submit(fetch_metrics, mn): mn
                for mn in model_names
            }

            for fut in concurrent.futures.as_completed(future_to_mn):
                mn = future_to_mn[fut]

                mn, cv_metrics, error = fut.result()

                if error:
                    skipped_models[mn] = error
                    continue

                run_id = latest_runs_by_branch.get(mn)

                experiment_results.append(
                    {
                        "model_name": mn,
                        "run_id": run_id,
                        "cv_metrics": cv_metrics,
                    }
                )
        
        if not experiment_results:
            raise RuntimeError(
                f"No valid model metrics found. Skipped models: {skipped_models}"
            )

        output_dict = update_champions(client, experiment_results, targets, config, fs)

        context.add_output_metadata({
            target: format_meta(info)
            for target, info in output_dict["champion_report"].items()
        })

        return output_dict

    return [champion_selector]


CHAMPION_ASSETS = create_champion_assets(experiment)