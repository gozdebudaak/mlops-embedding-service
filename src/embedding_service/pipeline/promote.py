"""Point the "champion" alias at a registered model version.

"champion" is the version that the next deploy releases: "make deploy" reads
the alias once and gives the pods the number. Moving the alias changes no
running pod. After a rollback of the release ("make rollback") the alias has
to be moved back as well, or the next deploy releases the same version again.

Run with: uv run python -m embedding_service.pipeline.promote [--version N]
or:       make promote            (the candidate)
          make promote VERSION=N
"""

from __future__ import annotations

import argparse

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from embedding_service.config import load_params
from embedding_service.tracking import CANDIDATE_ALIAS, CHAMPION_ALIAS, configure_mlflow


def current_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Version an alias points to, or None if the alias is not set."""
    try:
        return client.get_model_version_by_alias(name, alias).version
    except MlflowException:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        help=f"Version to promote. Default: the version with the '{CANDIDATE_ALIAS}' alias.",
    )
    args = parser.parse_args()

    params = load_params().mlflow
    configure_mlflow(params.experiment_name)
    client = MlflowClient()
    name = params.registered_model_name

    version = args.version or current_version(client, name, CANDIDATE_ALIAS)
    if version is None:
        raise SystemExit(f"No '{CANDIDATE_ALIAS}' version of {name}; pass --version.")
    client.get_model_version(name, version)  # fails if the version does not exist

    previous = current_version(client, name, CHAMPION_ALIAS)
    client.set_registered_model_alias(name, CHAMPION_ALIAS, version)
    print(f"{name}: '{CHAMPION_ALIAS}' now points to version {version} (was {previous})")
    if previous and previous != version:
        print(f"To point it back: make promote VERSION={previous}")


if __name__ == "__main__":
    main()
