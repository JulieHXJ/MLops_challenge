import mlflow
from mlflow.tracking import MlflowClient


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENTS_TO_CLEAN = [
    "Champion Registry",
    # 你也可以之后加其他 experiment 名字，比如：
    # "Model Training",
    # "model_train_comparison",
]


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    for exp_name in EXPERIMENTS_TO_CLEAN:
        exp = client.get_experiment_by_name(exp_name)

        if exp is None:
            print(f"Experiment '{exp_name}' not found. Skipping...")
            continue

        print(f"Cleaning experiment: {exp_name} (ID: {exp.experiment_id})")

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            run_view_type=mlflow.entities.ViewType.ACTIVE_ONLY,
            max_results=10000,
        )

        count = 0
        for run in runs:
            client.delete_run(run.info.run_id)
            count += 1

        print(f"Successfully deleted {count} active runs from '{exp_name}'.\n")


if __name__ == "__main__":
    main()