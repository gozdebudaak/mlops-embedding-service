"""The product catalog in memory: vectors, product rows and the search over them."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from embedding_service.config import CATALOG_EMBEDDINGS, CATALOG_MANIFEST, CATALOG_PRODUCTS
from embedding_service.embedder import Embedder
from embedding_service.lineage import file_sha256, read_json
from embedding_service.release import CATALOG_PART, fetch_release, released_location, s3_client
from embedding_service.service.registry import check_lineage
from embedding_service.tracking import connect

# Folder name of the catalog inside the artifacts of an "embed-catalog" run.
CATALOG_ARTIFACT_PATH = "catalog"


@dataclass(frozen=True)
class Catalog:
    """Catalog vectors and the product row behind each vector, in the same order."""

    run_id: str
    vectors: np.ndarray
    products: pd.DataFrame
    manifest: dict[str, Any]

    def search(self, query: np.ndarray, limit: int) -> list[tuple[int, float]]:
        """Row numbers and scores of the products most similar to the query, best first.

        All vectors have length 1, so the dot product is the cosine similarity.
        Every product is scored: an exact search, fast enough at this size.
        """
        scores = self.vectors @ query
        best = np.argsort(scores)[::-1][:limit]
        return [(int(row), float(scores[row])) for row in best]


def load_catalog(run_id: str) -> Catalog:
    """Download the catalog that one batch run produced and verify it before use.

    With MODEL_STORE set the catalog comes from the folder of the released
    version in the bucket, next to the classifier. Otherwise it comes from the
    artifacts of the run in MLflow.
    """
    location = released_location()
    with tempfile.TemporaryDirectory() as workdir:
        if location is not None:
            fetch_release(s3_client(), location, Path(workdir), part=CATALOG_PART)
            folder = Path(workdir) / CATALOG_PART
            # The folder was chosen by version number, not by run. It has to
            # be the catalog the classifier of that version names.
            stored_run_id = read_json(folder / CATALOG_MANIFEST.name)["mlflow_run_id"]
            if stored_run_id != run_id:
                raise RuntimeError(
                    f"{location.uri} holds the catalog of run {stored_run_id}, "
                    f"the classifier was trained on run {run_id}."
                )
        else:
            connect()
            folder = Path(
                mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path=CATALOG_ARTIFACT_PATH, dst_path=workdir
                )
            )
        return read_catalog(run_id, folder)


def read_catalog(run_id: str, folder: Path) -> Catalog:
    """Read a catalog folder into memory and check it against its manifest."""
    embeddings_file = folder / CATALOG_EMBEDDINGS.name
    manifest = read_json(folder / CATALOG_MANIFEST.name)
    if file_sha256(embeddings_file) != manifest["embeddings_sha256"]:
        raise RuntimeError(f"Catalog of run {run_id}: embeddings do not match the manifest.")
    vectors = np.load(embeddings_file)
    products = pd.read_parquet(folder / CATALOG_PRODUCTS.name)

    if not (len(vectors) == len(products) == manifest["rows"]):
        raise RuntimeError(f"Catalog of run {run_id}: vectors, products and manifest disagree.")
    return Catalog(run_id=run_id, vectors=vectors, products=products, manifest=manifest)


def check_catalog(catalog: Catalog, embedder: Embedder) -> None:
    """Refuse a catalog whose vectors this service cannot compare a query with."""
    embedding_model = catalog.manifest["embedding_model"]
    built_with = {
        "embedding_model_name": embedding_model["name"],
        "embedding_model_revision": embedding_model["revision"],
        "text_template_version": catalog.manifest["text_template_version"],
    }
    check_lineage(f"Catalog of run {catalog.run_id}", built_with, embedder)
