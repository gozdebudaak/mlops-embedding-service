"""MLflow connection settings and registry names shared by pipeline and service."""

from __future__ import annotations

import os

import mlflow

# A local SQLite file is enough for one machine and supports the model
# registry. Point MLFLOW_TRACKING_URI at a tracking server to share runs.
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"

# Aliases are movable pointers to a model version. Training sets "candidate";
# promotion moves "champion", which is the version the service loads.
CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"


def connect() -> None:
    """Select the tracking backend and registry for this process."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))


def configure_mlflow(experiment_name: str) -> None:
    """Connect and select the experiment that new runs are written to."""
    connect()
    mlflow.set_experiment(experiment_name)
