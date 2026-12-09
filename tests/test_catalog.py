import json

import numpy as np
import pandas as pd
import pytest

from embedding_service.lineage import file_sha256
from embedding_service.service import catalog as catalog_module
from embedding_service.service.catalog import Catalog, load_catalog

VECTORS = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
PRODUCTS = pd.DataFrame({"product_id": ["a", "b", "c", "d"]})


def test_search_returns_most_similar_rows_best_first():
    catalog = Catalog(run_id="run-1", vectors=VECTORS, products=PRODUCTS, manifest={})
    hits = catalog.search(np.array([1.0, 0.0], dtype=np.float32), limit=3)
    assert [row for row, _ in hits] == [0, 1, 2]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.6, 0.0])


def test_search_limit_larger_than_catalog_returns_everything():
    catalog = Catalog(run_id="run-1", vectors=VECTORS, products=PRODUCTS, manifest={})
    assert len(catalog.search(np.array([1.0, 0.0], dtype=np.float32), limit=50)) == 4


@pytest.fixture
def stored_catalog(tmp_path, monkeypatch):
    """A catalog folder on disk, served in place of the MLflow artifact store."""
    folder = tmp_path / "catalog"
    folder.mkdir()
    np.save(folder / "embeddings.npy", VECTORS)
    PRODUCTS.to_parquet(folder / "products.parquet", index=False)
    manifest = {"rows": 4, "embeddings_sha256": file_sha256(folder / "embeddings.npy")}
    (folder / "manifest.json").write_text(json.dumps(manifest))

    monkeypatch.setattr(catalog_module, "connect", lambda: None)
    monkeypatch.setattr(
        catalog_module.mlflow.artifacts, "download_artifacts", lambda **kwargs: str(folder)
    )
    return folder


def test_load_catalog_reads_vectors_products_and_manifest(stored_catalog):
    catalog = load_catalog("run-1")
    assert catalog.run_id == "run-1"
    assert np.array_equal(catalog.vectors, VECTORS)
    assert catalog.products["product_id"].tolist() == ["a", "b", "c", "d"]


def test_load_catalog_rejects_vectors_that_do_not_match_the_manifest(stored_catalog):
    np.save(stored_catalog / "embeddings.npy", VECTORS * 2)
    with pytest.raises(RuntimeError, match="do not match the manifest"):
        load_catalog("run-1")


def test_load_catalog_rejects_a_different_number_of_products(stored_catalog):
    PRODUCTS.head(3).to_parquet(stored_catalog / "products.parquet", index=False)
    with pytest.raises(RuntimeError, match="disagree"):
        load_catalog("run-1")


@pytest.fixture
def catalog_in_store(monkeypatch, fake_s3, published):
    """The service is pointed at the store, where version 3 is published."""
    monkeypatch.setattr(catalog_module, "released_location", lambda: published)
    monkeypatch.setattr(catalog_module, "s3_client", lambda: fake_s3)

    def no_registry() -> None:
        raise AssertionError("the registry was called")

    monkeypatch.setattr(catalog_module, "connect", no_registry)
    return published


def test_with_a_model_store_the_catalog_comes_from_the_release(catalog_in_store, fake_s3):
    catalog = load_catalog("run-1")

    assert catalog.run_id == "run-1"
    assert np.array_equal(catalog.vectors, VECTORS)
    assert catalog.products["product_id"].tolist() == ["a", "b", "c", "d"]
    assert all("/catalog/" in key for key in fake_s3.downloads)


def test_a_release_with_the_catalog_of_another_run_is_refused(catalog_in_store):
    with pytest.raises(RuntimeError, match="holds the catalog of run run-1"):
        load_catalog("run-2")
