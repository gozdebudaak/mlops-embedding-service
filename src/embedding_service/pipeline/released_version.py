"""Print the model version that the "champion" alias points to.

A deploy asks the registry this question once and writes the answer into the
release ("make deploy"). The pods are then given a version number and do not
read the alias themselves.

Run with: uv run python -m embedding_service.pipeline.released_version
"""

from __future__ import annotations

from mlflow import MlflowClient

from embedding_service.config import load_params
from embedding_service.pipeline.promote import current_version
from embedding_service.tracking import CHAMPION_ALIAS, connect


def main() -> None:
    name = load_params().mlflow.registered_model_name
    connect()
    version = current_version(MlflowClient(), name, CHAMPION_ALIAS)
    if version is None:
        raise SystemExit(f"No '{CHAMPION_ALIAS}' version of {name}; run 'make promote' first.")
    print(version)


if __name__ == "__main__":
    main()
