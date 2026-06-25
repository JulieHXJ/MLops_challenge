import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENTS_TO_RESTORE = [
    "Model Training and Evaluation",
    "Champion Registry",
]


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    deleted_experiments = client.search_experiments(
        view_type=ViewType.DELETED_ONLY
    )

    deleted_by_name = {
        exp.name: exp
        for exp in deleted_experiments
    }

    for exp_name in EXPERIMENTS_TO_RESTORE:
        exp = deleted_by_name.get(exp_name)

        if exp is None:
            print(f"Deleted experiment '{exp_name}' not found. Skipping...")
            continue

        client.restore_experiment(exp.experiment_id)
        print(
            f"Restored experiment: {exp.name} "
            f"(ID: {exp.experiment_id})"
        )


if __name__ == "__main__":
    main()