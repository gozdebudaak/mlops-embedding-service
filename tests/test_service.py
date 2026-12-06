import os
import threading

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from embedding_service.config import EmbeddingParams
from embedding_service.service import limit_library_threads
from embedding_service.service.app import create_app
from embedding_service.service.catalog import Catalog
from embedding_service.service.connections import ConnectionAges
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
    "catalog_run_id": "run-1",
}

# The part of the catalog manifest that the service checks at startup.
MATCHING_MANIFEST = {
    "embedding_model": {"name": "fake-model", "revision": "abc123"},
    "text_template_version": TEXT_TEMPLATE_VERSION,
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


def fake_catalog(manifest: dict) -> Catalog:
    """Four products. The fake query vector is identical to the first one."""
    return Catalog(
        run_id="run-1",
        vectors=np.array(
            [
                [0.5, 0.5, 0.5, 0.5],
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5, -0.5],
            ],
            dtype=np.float32,
        ),
        products=pd.DataFrame(
            {
                "product_id": ["p0", "p1", "p2", "p3"],
                "name": ["Strap top", "Vest top", "Slim jeans", "Winter boots"],
                "product_type": ["Vest top", "Vest top", "Trousers", "Boots"],
            }
        ),
        manifest=manifest,
    )


class CountingLoader:
    """Returns one fixed object and records how it was asked for."""

    def __init__(self, loaded: object) -> None:
        self.calls = 0
        self.arguments: list[tuple] = []
        self.loaded = loaded

    def __call__(self, *arguments):
        self.calls += 1
        self.arguments.append(arguments)
        return self.loaded


@pytest.fixture
def embedder_loader() -> CountingLoader:
    return CountingLoader(FakeEmbedder())


@pytest.fixture
def classifier_loader() -> CountingLoader:
    return CountingLoader(fake_classifier(MATCHING_TAGS))


@pytest.fixture
def catalog_loader() -> CountingLoader:
    return CountingLoader(fake_catalog(MATCHING_MANIFEST))


@pytest.fixture
def client(
    embedder_loader: CountingLoader,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
):
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=classifier_loader,
        catalog_loader=catalog_loader,
    )
    # The "with" block runs the startup and shutdown phases around the test.
    with TestClient(app) as test_client:
        embedder_loader.loaded.seen.clear()  # forget the warm-up text
        yield test_client


def test_healthz(client: TestClient):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_after_startup(client: TestClient):
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_not_ready_before_startup_and_after_shutdown(
    embedder_loader: CountingLoader,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
):
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=classifier_loader,
        catalog_loader=catalog_loader,
    )
    # Without the "with" block the startup phase has not run.
    assert TestClient(app).get("/readyz").status_code == 503
    assert TestClient(app).get("/healthz").status_code == 200
    with TestClient(app) as started:
        assert started.get("/readyz").status_code == 200
    assert TestClient(app).get("/readyz").status_code == 503


def test_startup_runs_one_warm_up_request(
    embedder_loader: CountingLoader,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
):
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=classifier_loader,
        catalog_loader=catalog_loader,
    )
    with TestClient(app):
        assert embedder_loader.loaded.seen == [build_text("warm-up", "warm-up")]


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


@pytest.mark.parametrize("path", ["/embed", "/predict", "/similar"])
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
    assert body["catalog"] == {"run_id": "run-1", "products": 4}
    assert body["embedding_model"] == {"name": "fake-model", "revision": "abc123"}
    assert body["text_template_version"] == TEXT_TEMPLATE_VERSION
    assert (body["inference_threads"], body["inference_concurrency"]) == (1, 1)
    assert body["connection_max_age_seconds"] == 30
    assert body["started_at"]


def test_thread_limit_is_passed_on_to_the_numeric_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("INFERENCE_THREADS", "2")

    limit_library_threads()

    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_an_explicit_openmp_setting_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("INFERENCE_THREADS", "2")

    limit_library_threads()

    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_cpu_settings_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    embedder_loader: CountingLoader,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
):
    monkeypatch.setenv("INFERENCE_THREADS", "2")
    monkeypatch.setenv("INFERENCE_CONCURRENCY", "3")
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=classifier_loader,
        catalog_loader=catalog_loader,
    )
    with TestClient(app) as started:
        body = started.get("/info").json()
    assert (body["inference_threads"], body["inference_concurrency"]) == (2, 3)


def test_similar_returns_products_best_first(client: TestClient):
    response = client.post("/similar", json={"name": "Strap top", "limit": 3})
    assert response.status_code == 200
    body = response.json()
    assert [item["product_id"] for item in body["results"]] == ["p0", "p1", "p2"]
    assert [item["score"] for item in body["results"]] == pytest.approx([1.0, 0.5, 0.0])
    assert body["results"][0] == {
        "product_id": "p0",
        "name": "Strap top",
        "product_type": "Vest top",
        "score": pytest.approx(1.0),
    }
    assert body["catalog_run_id"] == "run-1"


def test_similar_returns_five_products_by_default(client: TestClient):
    # The fake catalog has only four products, so all four come back.
    body = client.post("/similar", json={"name": "Strap top"}).json()
    assert len(body["results"]) == 4


@pytest.mark.parametrize("limit", [0, 51, "many"])
def test_similar_rejects_invalid_limit(client: TestClient, limit):
    assert client.post("/similar", json={"name": "Strap top", "limit": limit}).status_code == 422


def test_catalog_is_the_one_the_classifier_was_trained_on(
    client: TestClient, catalog_loader: CountingLoader
):
    assert catalog_loader.arguments == [(MATCHING_TAGS["catalog_run_id"],)]


def test_everything_is_loaded_once_for_many_requests(
    client: TestClient,
    embedder_loader: CountingLoader,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
):
    for _ in range(3):
        client.post("/embed", json={"name": "Strap top"})
        client.post("/predict", json={"name": "Strap top"})
        client.post("/similar", json={"name": "Strap top"})
    assert (embedder_loader.calls, classifier_loader.calls, catalog_loader.calls) == (1, 1, 1)


LINEAGE_KEYS = ["embedding_model_name", "embedding_model_revision", "text_template_version"]


@pytest.mark.parametrize("tag", LINEAGE_KEYS)
def test_startup_fails_when_classifier_was_trained_on_other_vectors(
    embedder_loader: CountingLoader, catalog_loader: CountingLoader, tag: str
):
    other = fake_classifier({**MATCHING_TAGS, tag: "something-else"})
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=lambda: other,
        catalog_loader=catalog_loader,
    )
    with pytest.raises(RuntimeError, match=tag), TestClient(app):
        pass


@pytest.mark.parametrize(
    "manifest",
    [
        {**MATCHING_MANIFEST, "embedding_model": {"name": "other", "revision": "abc123"}},
        {**MATCHING_MANIFEST, "embedding_model": {"name": "fake-model", "revision": "other"}},
        {**MATCHING_MANIFEST, "text_template_version": "other"},
    ],
)
def test_startup_fails_when_catalog_was_built_with_other_settings(
    embedder_loader: CountingLoader, classifier_loader: CountingLoader, manifest: dict
):
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=classifier_loader,
        catalog_loader=lambda run_id: fake_catalog(manifest),
    )
    with pytest.raises(RuntimeError, match="Catalog of run run-1"), TestClient(app):
        pass


def metric_lines(client: TestClient) -> list[str]:
    """The lines of /metrics that carry a value (no HELP and TYPE comments)."""
    response = client.get("/metrics")
    assert response.status_code == 200
    return [line for line in response.text.splitlines() if not line.startswith("#")]


def test_metrics_count_model_requests_by_route_and_status(client: TestClient) -> None:
    client.post("/predict", json={"name": "Slim fit jeans"})
    client.post("/predict", json={"name": "Wool coat"})
    client.post("/predict", json={"name": ""})  # refused by validation

    lines = metric_lines(client)

    assert 'embedding_service_requests_total{route="/predict",status="200"} 2.0' in lines
    assert 'embedding_service_requests_total{route="/predict",status="422"} 1.0' in lines
    assert 'embedding_service_request_duration_seconds_count{route="/predict"} 3.0' in lines
    assert "embedding_service_requests_in_progress 0.0" in lines


def test_metrics_do_not_count_probes_and_scrapes(client: TestClient) -> None:
    client.get("/healthz")
    client.get("/readyz")
    client.get("/metrics")

    assert not [
        line for line in metric_lines(client) if line.startswith("embedding_service_requests_total")
    ]


def test_metrics_use_one_label_for_all_unknown_paths(client: TestClient) -> None:
    client.get("/no-such-page-1")
    client.get("/no-such-page-2")

    lines = metric_lines(client)

    assert 'embedding_service_requests_total{route="unmatched",status="404"} 2.0' in lines


def test_metrics_name_the_loaded_models(client: TestClient) -> None:
    expected = (
        'embedding_service_model_info{catalog_run_id="run-1",'
        'classifier_version="7",embedding_model_revision="abc123"} 1.0'
    )

    assert expected in metric_lines(client)


class BlockingEmbedder(FakeEmbedder):
    """A model call that can be held, so that a test can fill the queue."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()  # not held until a test says so

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        self.entered.set()
        assert self.release.wait(timeout=5)
        return super().encode(texts, show_progress)


@pytest.fixture
def busy_service(
    monkeypatch: pytest.MonkeyPatch,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
):
    """A service that takes in one request at a time, with its model call held."""
    monkeypatch.setenv("INFERENCE_QUEUE_LIMIT", "1")
    embedder = BlockingEmbedder()
    app = create_app(
        embedder_loader=lambda: embedder,
        classifier_loader=classifier_loader,
        catalog_loader=catalog_loader,
    )
    with TestClient(app) as started:
        embedder.entered.clear()
        embedder.release.clear()
        answers: list[int] = []
        first = threading.Thread(
            target=lambda: answers.append(
                started.post("/predict", json={"name": "Slim fit jeans"}).status_code
            )
        )
        first.start()
        assert embedder.entered.wait(timeout=5)  # the first request is in the model
        try:
            yield started, embedder, first, answers
        finally:
            embedder.release.set()
            first.join(timeout=5)


def test_a_request_beyond_the_queue_limit_is_refused_at_once(busy_service) -> None:
    client, _, _, _ = busy_service

    refused = client.post("/predict", json={"name": "Wool coat"})

    assert refused.status_code == 503
    assert refused.headers["Retry-After"] == "1"


def test_a_refused_request_does_not_stop_the_one_in_the_model(busy_service) -> None:
    client, embedder, first, answers = busy_service
    client.post("/predict", json={"name": "Wool coat"})  # refused

    embedder.release.set()
    first.join(timeout=5)

    assert answers == [200]
    # The place is free again.
    assert client.post("/predict", json={"name": "Wool coat"}).status_code == 200


def test_the_health_endpoints_answer_while_the_queue_is_full(busy_service) -> None:
    client, _, _, _ = busy_service

    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_refused_requests_are_counted_but_not_timed(busy_service) -> None:
    client, embedder, first, _ = busy_service
    client.post("/predict", json={"name": "Wool coat"})  # refused
    embedder.release.set()
    first.join(timeout=5)

    lines = metric_lines(client)

    assert 'embedding_service_requests_total{route="/predict",status="503"} 1.0' in lines
    assert 'embedding_service_requests_total{route="/predict",status="200"} 1.0' in lines
    assert 'embedding_service_request_duration_seconds_count{route="/predict"} 1.0' in lines
    assert "embedding_service_requests_in_progress 0.0" in lines


def test_queue_limit_comes_from_the_environment(busy_service) -> None:
    client, _, _, _ = busy_service

    assert client.get("/info").json()["inference_queue_limit"] == 1


def test_queue_limit_has_a_default(client: TestClient) -> None:
    assert client.get("/info").json()["inference_queue_limit"] == 10


class HandClock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_an_old_connection_is_ended_with_the_answer(client: TestClient) -> None:
    clock = HandClock()
    client.app.state.connections = ConnectionAges(30, clock=clock, spread=lambda low, high: 1.0)

    first = client.post("/predict", json={"name": "Slim fit jeans"})
    clock.now = 31
    last = client.post("/predict", json={"name": "Slim fit jeans"})
    after = client.post("/predict", json={"name": "Slim fit jeans"})

    assert "connection" not in first.headers
    # The request is answered as usual; only the header is added.
    assert (last.status_code, last.headers["connection"]) == (200, "close")
    assert "connection" not in after.headers


def test_ended_connections_are_counted(client: TestClient) -> None:
    clock = HandClock()
    client.app.state.connections = ConnectionAges(30, clock=clock, spread=lambda low, high: 1.0)
    client.get("/healthz")
    clock.now = 31
    client.get("/healthz")

    assert "embedding_service_connections_closed_total 1.0" in metric_lines(client)


def test_connection_age_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    embedder_loader: CountingLoader,
    classifier_loader: CountingLoader,
    catalog_loader: CountingLoader,
) -> None:
    monkeypatch.setenv("CONNECTION_MAX_AGE_SECONDS", "0")
    app = create_app(
        embedder_loader=embedder_loader,
        classifier_loader=classifier_loader,
        catalog_loader=catalog_loader,
    )
    with TestClient(app) as started:
        assert started.get("/info").json()["connection_max_age_seconds"] == 0
