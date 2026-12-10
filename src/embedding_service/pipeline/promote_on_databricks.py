"""Point the "champion" alias at a version of the model in Unity Catalog.

The same step as promote.py, against another registry: the model is
catalog.schema.model in the workspace, not a name on the MLflow server of the
laptop. Moving the alias changes nothing that runs; it decides what the next
deploy or the next serving endpoint loads.

Run with: uv run python -m embedding_service.pipeline.promote_on_databricks [--version N]
or:       make dbx-promote            (the candidate)
          make dbx-promote VERSION=N
          make dbx-model              (only shows the versions and aliases)
"""

from __future__ import annotations

import argparse
import os

from mlflow import MlflowClient

from embedding_service.config import load_params
from embedding_service.pipeline.promote import promote
from embedding_service.tables import full_name
from embedding_service.tracking import CANDIDATE_ALIAS, CHAMPION_ALIAS

PROFILE_ENV = "DATABRICKS_CONFIG_PROFILE"


def profile_suffix() -> str:
    profile = os.environ.get(PROFILE_ENV, "")
    return f"://{profile}" if profile else ""


def registry_uri() -> str:
    """The model registry of the workspace in Unity Catalog, for the CLI profile."""
    return f"databricks-uc{profile_suffix()}"


def workspace_client() -> MlflowClient:
    """An MLflow client for the workspace of the CLI profile.

    "databricks" is the tracking server of the workspace, "databricks-uc" its
    model registry in Unity Catalog. The sign-in is the one of the CLI.
    """
    return MlflowClient(tracking_uri=f"databricks{profile_suffix()}", registry_uri=registry_uri())


def describe(client: MlflowClient, name: str) -> str:
    """The versions of the model and where the two aliases point."""
    model = client.get_registered_model(name)
    aliases = dict(model.aliases)
    lines = [f"{name}:"]
    for version in sorted(
        client.search_model_versions(f"name='{name}'"), key=lambda v: -int(v.version)
    ):
        tags = client.get_model_version(name, version.version).tags
        marks = [alias for alias, number in aliases.items() if str(number) == str(version.version)]
        lines.append(
            f"  version {version.version}  embeddings v{tags.get('embeddings_version', '?')}, "
            f"products v{tags.get('products_version', '?')}, "
            f"commit {tags.get('git_commit', '?')[:7]}"
            + (f"  <- {', '.join(sorted(marks))}" if marks else "")
        )
    for alias in (CANDIDATE_ALIAS, CHAMPION_ALIAS):
        if alias not in aliases:
            lines.append(f"  no '{alias}' alias")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Version to promote. Default: the candidate.")
    parser.add_argument("--show", action="store_true", help="Change nothing, only show.")
    args = parser.parse_args()

    names = load_params().databricks
    name = full_name(names.catalog, names.schema, names.model_name)
    client = workspace_client()
    if not args.show:
        print(promote(client, name, args.version, command="make dbx-promote"))
    print(describe(client, name))


if __name__ == "__main__":
    main()
