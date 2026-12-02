from pathlib import Path

import mlflow
from mlflow import MlflowClient

EXPERIMENT = "delivery-delay"


def configure_tracking(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    database = (work_dir / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{database}")


def experiment_id(work_dir: Path) -> str:
    configure_tracking(work_dir)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is not None:
        return experiment.experiment_id
    return client.create_experiment(EXPERIMENT, artifact_location=(work_dir / "mlartifacts").resolve().as_uri())
