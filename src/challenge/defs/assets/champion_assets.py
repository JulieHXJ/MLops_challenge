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
        group_name="model_train_eval",
        ins={
            f"{mn}_model": dg.AssetIn(f"{mn}_model_metrics")
            for mn in model_names
        },
        io_manager_key="lakefs_io_manager"
    )
    def champion_selector(context: dg.AssetExecutionContext, **model_assets):
        """Compare all models per target, crown champion per target."""
        client = MlflowClient()
        print(f"model assets: {model_assets}")

        # Build experiment_results list from all model asset outputs
        experiment_results = []
        for model_name in model_names:
            asset = model_assets[f"{model_name}_model"]

            # Fetch run_id from MLflow directly instead of trusting the LakeFS dict
            runs = client.search_runs(
                experiment_ids=[
                    client.get_experiment_by_name("Model Training and Evaluation").experiment_id
                ],
                filter_string=f"tags.lakefs_branch = '{model_name}'",
                order_by=["start_time DESC"],
                max_results=1,
            )
            run_id = runs[0].info.run_id if runs else None

            experiment_results.append({
                "model_name": model_name,
                "run_id": run_id,
                "cv_metrics": asset.get("cv_metrics", {}),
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