import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_service.config import EmbeddingParams
from embedding_service.service.app import create_app
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text

PARAMS = EmbeddingParams(
    model_name="fake-model", model_revision="abc123", batch_size=8, normalize=True
)


class FakeEmbedder:
    """Stands in for the real model: no download, fixed 4-dimensional vectors."""

    params = PARAMS

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        self.seen.extend(texts)
        return np.tile(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32), (len(texts), 1))


class CountingLoader:
    """Records how many times the service asked for the model."""

    def __init__(self) -> None:
        self.calls = 0
        self.embedder = FakeEmbedder()

    def __call__(self) -> FakeEmbedder:
        self.calls += 1
        return self.embedder


@pytest.fixture
def loader() -> CountingLoader:
    return CountingLoader()


@pytest.fixture
def client(loader: CountingLoader):
    # The "with" block runs the startup and shutdown phases around the test.
    with TestClient(create_app(embedder_loader=loader)) as test_client:
        yield test_client


def test_healthz(client: TestClient):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_embed_returns_vector_and_what_built_it(client: TestClient):
    response = client.post("/embed", json={"name": "Strap top", "description": "Jersey top."})
    assert response.status_code == 200
    assert response.json() == {
        "embedding": [0.5, 0.5, 0.5, 0.5],
        "dimension": 4,
        "embedding_model_revision": "abc123",
        "text_template_version": TEXT_TEMPLATE_VERSION,
    }


def test_embed_builds_text_like_the_batch_job(client: TestClient, loader: CountingLoader):
    client.post("/embed", json={"name": "  Strap   top ", "description": "Jersey\n top"})
    assert loader.embedder.seen == [build_text("  Strap   top ", "Jersey\n top")]


def test_description_is_optional(client: TestClient, loader: CountingLoader):
    response = client.post("/embed", json={"name": "Strap top"})
    assert response.status_code == 200
    assert loader.embedder.seen == ["Strap top"]


@pytest.mark.parametrize("body", [{}, {"name": ""}, {"name": "   "}, {"name": "x" * 301}])
def test_embed_rejects_invalid_input(client: TestClient, body: dict):
    assert client.post("/embed", json=body).status_code == 422


def test_model_is_loaded_once_for_many_requests(client: TestClient, loader: CountingLoader):
    for _ in range(3):
        client.post("/embed", json={"name": "Strap top"})
    assert loader.calls == 1
