"""A released model version as one folder in object storage (S3).

The model registry (MLflow) is where versions are built, compared and
promoted. A version that is released is copied out of it into a bucket, as a
folder that holds everything the service needs to serve that version:

    <store>/<model name>/<version>/release.json
    <store>/<model name>/<version>/classifier/...   the MLflow model folder
    <store>/<model name>/<version>/catalog/...      vectors, products, manifest

"release.json" lists every file with its size and SHA-256 and carries the
tags of the version. It is written last, and only if it does not exist yet:
a folder that has it is complete, and a version is published once.

The service then starts from this folder alone. It needs the bucket, and
neither the registry nor its database.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from embedding_service.config import load_params
from embedding_service.lineage import file_sha256

# Where the released models are, as "s3://<bucket>/<folder>". When it is set,
# the service loads from there and never calls the registry.
MODEL_STORE_ENV = "MODEL_STORE"

# A version number of the registered model. When it is set, the service loads
# exactly that version and does not read the alias. The Helm chart sets it, so
# that which model runs is part of the release and not decided by each pod at
# the moment it happens to start.
MODEL_VERSION_ENV = "MODEL_VERSION"

RELEASE_MANIFEST = "release.json"
CLASSIFIER_PART = "classifier"
CATALOG_PART = "catalog"

# Changes when the layout of the folder or of release.json changes, so that a
# service can refuse a release it does not know how to read.
RELEASE_FORMAT = 1


class ReleaseExists(RuntimeError):
    """The version is already in the store, with other content."""


@dataclass(frozen=True)
class ReleaseLocation:
    """The folder of one model version in the store."""

    bucket: str
    prefix: str
    name: str
    version: str

    def key(self, relative: str) -> str:
        return f"{self.prefix}/{relative}"

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}"


def release_location(store: str, name: str, version: str) -> ReleaseLocation:
    """The folder of one version below a store address like "s3://bucket/releases"."""
    parsed = urlparse(store)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"A model store is written as s3://<bucket>/<folder>, not {store!r}.")
    parts = [parsed.path.strip("/"), name, str(version)]
    return ReleaseLocation(
        bucket=parsed.netloc,
        prefix="/".join(part for part in parts if part),
        name=name,
        version=str(version),
    )


def released_location(version: str | None = None) -> ReleaseLocation | None:
    """The release this process is told to load, or None when it uses the registry."""
    store = os.environ.get(MODEL_STORE_ENV)
    if not store:
        return None
    version = version or os.environ.get(MODEL_VERSION_ENV)
    if not version:
        # A bucket has no aliases. Which version runs is decided by the
        # deploy, which asks the registry once and writes the number down.
        raise RuntimeError(f"{MODEL_STORE_ENV} is set, so {MODEL_VERSION_ENV} is required.")
    return release_location(store, load_params().mlflow.registered_model_name, version)


def s3_client() -> Any:
    """A client for S3 with the credentials of the environment.

    On a laptop those come from AWS_PROFILE, in a pod from the role of its
    service account. The code is the same, and holds no key.

    A pod that cannot reach S3 should fail within seconds and be restarted,
    not hang: short timeouts, and a few retries for errors that pass.
    """
    return boto3.client(
        "s3",
        config=Config(
            connect_timeout=5,
            read_timeout=30,
            retries={"mode": "standard", "max_attempts": 5},
        ),
    )


def describe_files(folder: Path) -> dict[str, dict[str, Any]]:
    """Every file below a folder: its path, size and SHA-256."""
    return {
        path.relative_to(folder).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def error_code(error: ClientError) -> str:
    return str(error.response.get("Error", {}).get("Code", ""))


def read_manifest(client: Any, location: ReleaseLocation) -> dict[str, Any] | None:
    """release.json of a version, or None when the version is not in the store."""
    try:
        answer = client.get_object(Bucket=location.bucket, Key=location.key(RELEASE_MANIFEST))
    except ClientError as error:
        if error_code(error) in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise
    return json.loads(answer["Body"].read())


def publish_release(
    client: Any, location: ReleaseLocation, folder: Path, manifest: dict[str, Any]
) -> bool:
    """Copy a release folder into the store. False when it was there already.

    A version that is in the store is never written again. When the files
    there are the same as the ones given, nothing is done and that is fine: a
    publish that runs twice must not fail. When they differ, the publish is
    refused, because pods that start tomorrow have to get what pods got today.
    """

    def already_there(existing: dict[str, Any]) -> bool:
        if existing["files"] != manifest["files"]:
            raise ReleaseExists(
                f"{location.uri} exists with other content. A release is never "
                "overwritten: register a new version instead."
            )
        return False

    existing = read_manifest(client, location)
    if existing is not None:
        return already_there(existing)

    for relative in manifest["files"]:
        client.upload_file(str(folder / relative), location.bucket, location.key(relative))

    # The manifest goes last and makes the release visible. "IfNoneMatch" asks
    # S3 to write only if there is no such object: of two publishes at the
    # same moment one gets an error instead of replacing the other's manifest.
    try:
        client.put_object(
            Bucket=location.bucket,
            Key=location.key(RELEASE_MANIFEST),
            Body=json.dumps(manifest, indent=2, sort_keys=True).encode(),
            ContentType="application/json",
            IfNoneMatch="*",
        )
    except ClientError as error:
        if error_code(error) != "PreconditionFailed":
            raise
        existing = read_manifest(client, location)
        if existing is None:
            raise
        return already_there(existing)
    return True


def fetch_release(
    client: Any, location: ReleaseLocation, destination: Path, part: str | None = None
) -> dict[str, Any]:
    """Download a release, or one part of it, and verify every file.

    Returns release.json. A file that is not what the manifest says is an
    error: the service does not start with a model nobody released.
    """
    manifest = read_manifest(client, location)
    if manifest is None:
        raise RuntimeError(f"No release at {location.uri}: publish the version first.")
    if manifest.get("format") != RELEASE_FORMAT:
        raise RuntimeError(
            f"{location.uri} has format {manifest.get('format')!r}; "
            f"this service reads format {RELEASE_FORMAT}."
        )
    for relative, expected in manifest["files"].items():
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"{location.uri}: {relative!r} is not a path inside the release.")
        if part is not None and path.parts[0] != part:
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(location.bucket, location.key(relative), str(target))
        if file_sha256(target) != expected["sha256"]:
            raise RuntimeError(f"{location.uri}: {relative} does not match release.json.")
    return manifest
