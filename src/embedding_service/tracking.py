"""MLflow connection settings shared by all pipeline steps."""

from __future__ import annotations

import os

import mlflow

# A local SQLite file is enough for one machine and supports the model
# registry. Point MLFLOW_TRACKING_URI at a tracking server to share runs.
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def configure_mlflow(experiment_name: str) -> None:
    """Select the tracking backend and the experiment for this process."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(experiment_name)
