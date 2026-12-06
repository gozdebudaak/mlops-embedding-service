"""MLflow connection settings and registry names shared by pipeline and service."""

from __future__ import annotations

import os

import mlflow

# Everything talks to the MLflow server ("make mlflow-ui"), nothing opens its
# database or its artifact folder directly. The server then is the one place
# that knows where runs and artifacts are stored, and a client on another
# machine (a pod) reaches both over HTTP. Set MLFLOW_TRACKING_URI where the
# server has another address.
DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"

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
