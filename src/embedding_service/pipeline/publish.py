"""Copy one model version from the registry into the model store (S3).

The registry knows which version is the champion; the cluster does not ask
it. Publishing is the step in between: it takes the classifier and the
catalog it was trained on out of MLflow and writes them to the bucket as one
folder (see embedding_service.release). A deploy then names the version
number, and the pods read that folder.

Run with: uv run python -m embedding_service.pipeline.publish --store s3://<bucket>/releases
or:       make publish            (the champion)
          make publish VERSION=4  (one version by number)
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient

from embedding_service.config import load_params
from embedding_service.pipeline.promote import current_version
from embedding_service.release import (
    CATALOG_PART,
    CLASSIFIER_PART,
    RELEASE_FORMAT,
    ReleaseExists,
    describe_files,
    publish_release,
    release_location,
    s3_client,
)
from embedding_service.service.catalog import CATALOG_ARTIFACT_PATH
from embedding_service.tracking import CHAMPION_ALIAS, connect


def collect_release(client: MlflowClient, name: str, version: str, folder: Path) -> dict[str, Any]:
    """Download what one version needs into a folder and describe it."""
    record = client.get_model_version(name, version)
    tags = dict(record.tags)

    with tempfile.TemporaryDirectory() as downloads:
        model_folder = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}/{version}", dst_path=str(Path(downloads) / "model")
        )
        shutil.copytree(model_folder, folder / CLASSIFIER_PART)
        # The classifier names the batch run whose catalog it was trained
        # on. The two are released together, as the service loads them.
        catalog_folder = mlflow.artifacts.download_artifacts(
            run_id=tags["catalog_run_id"],
            artifact_path=CATALOG_ARTIFACT_PATH,
            dst_path=str(Path(downloads) / "catalog"),
        )
        shutil.copytree(catalog_folder, folder / CATALOG_PART)

    return {
        "format": RELEASE_FORMAT,
        "model_name": name,
        "version": str(version),
        "tags": tags,
        "training_run_id": record.run_id,
        "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": describe_files(folder),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", required=True, help="s3://<bucket>/<folder>")
    parser.add_argument("--version", help="version number; default: the champion")
    args = parser.parse_args()

    name = load_params().mlflow.registered_model_name
    connect()
    client = MlflowClient()
    version = args.version or current_version(client, name, CHAMPION_ALIAS)
    if version is None:
        raise SystemExit(f"No '{CHAMPION_ALIAS}' version of {name}; run 'make promote' first.")
    location = release_location(args.store, name, version)

    with tempfile.TemporaryDirectory() as workdir:
        folder = Path(workdir)
        manifest = collect_release(client, name, version, folder)
        size = sum(entry["bytes"] for entry in manifest["files"].values()) / 1e6
        try:
            written = publish_release(s3_client(), location, folder, manifest)
        except ReleaseExists as error:
            raise SystemExit(str(error)) from error

    files = len(manifest["files"])
    if written:
        print(f"Published {name} version {version}: {files} files, {size:.1f} MB")
    else:
        print(f"{name} version {version} is already published with the same {files} files")
    print(location.uri)


if __name__ == "__main__":
    main()
