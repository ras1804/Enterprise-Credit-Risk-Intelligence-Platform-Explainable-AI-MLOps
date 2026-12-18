import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params(path: str | Path = DEFAULT_PARAMS_PATH) -> dict:
    with open(path, "r") as file:
        return yaml.safe_load(file)


def configure_mlflow(params: dict) -> str:
    """
    Point MLflow at the project's tracking store.

    The tracking URI is set explicitly so that training (main.py),
    the Streamlit app and the Docker image all read and write the
    same store, regardless of the MLflow version's default.
    """

    import mlflow

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        params["mlflow"]["tracking_uri"],
    )

    mlflow.set_tracking_uri(tracking_uri)

    return tracking_uri
