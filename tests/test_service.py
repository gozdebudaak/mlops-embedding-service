import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_service.config import EmbeddingParams
from embedding_service.service.app import create_app
from embedding_service.service.registry import LoadedClassifier
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text

PARAMS = EmbeddingParams(
    model_name="fake-model", model_revision="abc123", batch_size=8, normalize=True
)

# The lineage tags that train_classifier.py writes on a registered version.
MATCHING_TAGS = {
    "embedding_model_name": "fake-model",
    "embedding_model_revision": "abc123",
    "text_template_version": TEXT_TEMPLATE_VERSION,
    "git_commit": "c0ffee",
    "data_content_sha256": "d474",
}


class FakeEmbedder:
    """Stands in for the real model: no download, fixed 4-dimensional vectors."""

    params = PARAMS

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        self.seen.extend(texts)
        return np.tile(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32), (len(texts), 1))


class FakeSklearnModel:
    """Always answers with the same probabilities for four categories."""

    classes_ = np.array(["Dress", "Sweater", "Top", "Trousers"])

    def predict_proba(self, vectors: np.ndarray) -> np.ndarray:
        return np.tile(np.array([0.1, 0.2, 0.6, 0.1]), (len(vectors), 1))


def fake_classifier(tags: dict[str, str]) -> LoadedClassifier:
    return LoadedClassifier(
        name="fake-classifier",
        version="7",
        loaded_from_alias="champion",
        tags=tags,
        model=FakeSklearnModel(),
    )


class CountingLoader:
    """Returns one fixed object and records how many times it was asked for."""

    def __init__(self, loaded: object) -> None:
        self.calls = 0
        self.loaded = loaded

    def __call__(self):
        self.calls += 1
        return self.loaded


@pytest.fixture
def embedder_loader() -> CountingLoader:
    return CountingLoader(FakeEmbedder())


@pytest.fixture
def classifier_loader() -> CountingLoader:
    return CountingLoader(fake_classifier(MATCHING_TAGS))


@pytest.fixture
def client(embedder_loader: CountingLoader, classifier_loader: CountingLoader):
    app = create_app(embedder_loader=embedder_loader, classifier_loader=classifier_loader)
    # The "with" block runs the startup and shutdown phases around the test.
    with TestClient(app) as test_client:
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


def test_embed_builds_text_like_the_batch_job(client: TestClient, embedder_loader: CountingLoader):
    client.post("/embed", json={"name": "  Strap   top ", "description": "Jersey\n top"})
    assert embedder_loader.loaded.seen == [build_text("  Strap   top ", "Jersey\n top")]


def test_description_is_optional(client: TestClient, embedder_loader: CountingLoader):
    response = client.post("/embed", json={"name": "Strap top"})
    assert response.status_code == 200
    assert embedder_loader.loaded.seen == ["Strap top"]


@pytest.mark.parametrize("path", ["/embed", "/predict"])
@pytest.mark.parametrize("body", [{}, {"name": ""}, {"name": "   "}, {"name": "x" * 301}])
def test_invalid_input_is_rejected(client: TestClient, path: str, body: dict):
    assert client.post(path, json=body).status_code == 422


def test_predict_returns_best_category_alternatives_and_version(client: TestClient):
    response = client.post("/predict", json={"name": "Strap top", "description": "Jersey top."})
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "Top"
    assert body["probability"] == pytest.approx(0.6)
    assert [item["category"] for item in body["alternatives"]] == ["Sweater", "Trousers"]
    assert body["classifier_version"] == "7"


def test_predict_builds_text_like_the_batch_job(
    client: TestClient, embedder_loader: CountingLoader
):
    client.post("/predict", json={"name": "Strap top", "description": "Jersey top."})
    assert embedder_loader.loaded.seen == [build_text("Strap top", "Jersey top.")]


def test_info_reports_what_was_loaded(client: TestClient):
    body = client.get("/info").json()
    assert body["classifier"] == {
        "name": "fake-classifier",
        "version": "7",
        "loaded_from_alias": "champion",
        "git_commit": "c0ffee",
        "data_content_sha256": "d474",
    }
    assert body["embedding_model"] == {"name": "fake-model", "revision": "abc123"}
    assert body["text_template_version"] == TEXT_TEMPLATE_VERSION
    assert body["started_at"]


def test_models_are_loaded_once_for_many_requests(
    client: TestClient, embedder_loader: CountingLoader, classifier_loader: CountingLoader
):
    for _ in range(3):
        client.post("/embed", json={"name": "Strap top"})
        client.post("/predict", json={"name": "Strap top"})
    assert embedder_loader.calls == 1
    assert classifier_loader.calls == 1


@pytest.mark.parametrize(
    "tag", ["embedding_model_name", "embedding_model_revision", "text_template_version"]
)
def test_startup_fails_when_classifier_was_trained_on_other_vectors(
    embedder_loader: CountingLoader, tag: str
):
    other = fake_classifier({**MATCHING_TAGS, tag: "something-else"})
    app = create_app(embedder_loader=embedder_loader, classifier_loader=lambda: other)
    with pytest.raises(RuntimeError, match=tag), TestClient(app):
        pass
