import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

from embedding_service import release
from embedding_service.config import SCHEMA_ENV
from embedding_service.lineage import file_sha256


class FakeS3:
    """A bucket in memory that answers the calls the code makes as S3 does."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[str] = []
        self.downloads: list[str] = []

    def get_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **options: str) -> None:
        if options.get("IfNoneMatch") == "*" and (Bucket, Key) in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.objects[(Bucket, Key)] = Body

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        self.uploads.append(Key)
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        self.downloads.append(Key)
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])


@pytest.fixture
def fake_s3() -> FakeS3:
    return FakeS3()


@pytest.fixture(autouse=True)
def no_model_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests decide where models come from, not the shell they are run in."""
    monkeypatch.delenv(release.MODEL_STORE_ENV, raising=False)
    monkeypatch.delenv(release.MODEL_VERSION_ENV, raising=False)
    monkeypatch.delenv(SCHEMA_ENV, raising=False)


CATALOG_VECTORS = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
CATALOG_PRODUCTS = pd.DataFrame({"product_id": ["a", "b", "c", "d"]})


@pytest.fixture
def release_folder(tmp_path: Path) -> Path:
    """What the publish step collects for one version: a classifier and its catalog."""
    folder = tmp_path / "release"
    classifier = folder / release.CLASSIFIER_PART
    classifier.mkdir(parents=True)
    (classifier / "MLmodel").write_text("flavors: sklearn\n")
    (classifier / "model.skops").write_bytes(b"weights of version 3")

    catalog = folder / release.CATALOG_PART
    catalog.mkdir()
    np.save(catalog / "embeddings.npy", CATALOG_VECTORS)
    CATALOG_PRODUCTS.to_parquet(catalog / "products.parquet", index=False)
    manifest = {
        "rows": 4,
        "embeddings_sha256": file_sha256(catalog / "embeddings.npy"),
        "mlflow_run_id": "run-1",
    }
    (catalog / "manifest.json").write_text(json.dumps(manifest))
    return folder


def release_manifest(folder: Path) -> dict:
    """release.json for a folder, as the publish step writes it."""
    return {
        "format": release.RELEASE_FORMAT,
        "model_name": "classifier",
        "version": "3",
        "tags": {"catalog_run_id": "run-1"},
        "files": release.describe_files(folder),
    }


@pytest.fixture
def published(fake_s3: FakeS3, release_folder: Path) -> release.ReleaseLocation:
    """Version 3 in the store s3://models/releases."""
    location = release.release_location("s3://models/releases", "classifier", "3")
    release.publish_release(fake_s3, location, release_folder, release_manifest(release_folder))
    fake_s3.uploads.clear()
    return location
