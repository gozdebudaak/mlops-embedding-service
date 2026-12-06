"""Real-time inference API.

The process has two phases. Startup is slow and happens once: the embedding
model, the released classifier and the catalog vectors are loaded into memory.
After that every request is fast, because it only uses what is already loaded.

Run with: uv run uvicorn embedding_service.service.app:app --port 8000
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import anyio.to_thread
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from embedding_service.config import load_params
from embedding_service.embedder import Embedder, set_inference_threads
from embedding_service.service import INFERENCE_THREADS_ENV
from embedding_service.service.catalog import Catalog, check_catalog, load_catalog
from embedding_service.service.connections import ConnectionAges
from embedding_service.service.metrics import UNMEASURED_PATHS, ServiceMetrics
from embedding_service.service.registry import LoadedClassifier, check_classifier, load_classifier
from embedding_service.service.schemas import (
    CatalogInfo,
    CategoryScore,
    ClassifierInfo,
    EmbeddingModelInfo,
    EmbedResponse,
    InfoResponse,
    PredictResponse,
    ProductText,
    SimilarProduct,
    SimilarRequest,
    SimilarResponse,
)
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text

logger = logging.getLogger("embedding_service.service")

# Categories returned by /predict: the best one plus two alternatives.
TOP_CATEGORIES = 3

# Two settings decide how one process uses the CPU. Both default to 1,
# because that is where a CPU core gave the most requests when measured:
# one process, one request in the model at a time, one thread for that call.
# Capacity then comes from more processes (pods), not from more threads.
#
# INFERENCE_THREADS: CPU threads one request may use, in every numeric
# library (torch, numpy, scikit-learn).
# INFERENCE_CONCURRENCY: requests that may run in the models at the same time;
# the others wait in a queue inside the process.
INFERENCE_CONCURRENCY_ENV = "INFERENCE_CONCURRENCY"

# INFERENCE_QUEUE_LIMIT: requests one process takes in at the same time, the
# one in the models and the ones waiting for it. A request beyond that is
# refused at once with 503 ("load shedding").
#
# Without a limit the queue grows for as long as requests arrive faster than
# they are answered. Callers give up after their timeout, the process does not
# know and goes on computing their answers, and soon every answer is for
# someone who has left (measured: see "Load shedding" in the README). With a
# limit, the callers that are taken in get their answer in time and the
# others hear "busy" in a millisecond and can try again or do without.
#
# The default of 10 was measured, not calculated. The calculation said 16:
# a request takes about 15 ms of CPU, so the last one in a full queue would
# wait about 240 ms, just under the 250 ms that 95 % of the requests have to
# meet. Under overload 95 % of the answers then took up to 335 ms: a busy pod
# needs closer to 19 ms per request, and when the queue is always full every
# request waits the longest time, not the average one. With 10 the same
# overload gave 194 ms.
INFERENCE_QUEUE_LIMIT_ENV = "INFERENCE_QUEUE_LIMIT"
DEFAULT_QUEUE_LIMIT = 10
# What a refused caller is told to wait, in seconds (the Retry-After header).
RETRY_AFTER_SECONDS = 1

# CONNECTION_MAX_AGE_SECONDS: how long a caller may keep one connection open
# before the process ends it with "Connection: close" (see connections.py).
# 0 means never.
#
# The value is how long a new pod waits for its share of the traffic. It
# should not be longer than the autoscaler takes to add a pod (15 s to
# decide, about 10 s to start one here), or the pod is there and idle. Much
# shorter only costs: every new connection is a handshake for the caller.
CONNECTION_MAX_AGE_ENV = "CONNECTION_MAX_AGE_SECONDS"
DEFAULT_CONNECTION_MAX_AGE = 30


def setting(name: str, default: int = 1) -> int:
    """An integer setting from the environment."""
    return int(os.environ.get(name, default))


def load_embedder() -> Embedder:
    """Load the embedding model pinned in params.yaml."""
    return Embedder.load(load_params().embedding)


def embed_product(request: Request, product: ProductText) -> np.ndarray:
    """Build the model input like the batch job does and return its vector."""
    embedder: Embedder = request.app.state.embedder
    return embedder.encode([build_text(product.name, product.description)])[0]


def warm_up(embedder: Embedder, classifier: LoadedClassifier, catalog: Catalog) -> None:
    """Do the work of one request, so that the first real request is not the slow one.

    It is also a self-test: if the loaded parts cannot work together, this
    raises and the process stops before it takes traffic.
    """
    vector = embedder.encode([build_text("warm-up", "warm-up")])[0]
    classifier.top_categories(vector, TOP_CATEGORIES)
    catalog.search(vector, limit=1)


def create_app(
    embedder_loader: Callable[[], Embedder] = load_embedder,
    classifier_loader: Callable[[], LoadedClassifier] = load_classifier,
    catalog_loader: Callable[[str], Catalog] = load_catalog,
) -> FastAPI:
    """Build the application. Tests pass loaders that return fake models."""
    metrics = ServiceMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once, before the first request is accepted.
        threads = set_inference_threads(setting(INFERENCE_THREADS_ENV))
        # Plain "def" endpoints run in a thread pool; its size is the number
        # of requests that can be inside the models at once.
        limiter = anyio.to_thread.current_default_thread_limiter()
        limiter.total_tokens = setting(INFERENCE_CONCURRENCY_ENV)
        app.state.queue_limit = setting(INFERENCE_QUEUE_LIMIT_ENV, DEFAULT_QUEUE_LIMIT)
        logger.info(
            "Model calls at the same time: %d, threads per call: %d, requests taken in: %d",
            limiter.total_tokens,
            threads,
            app.state.queue_limit,
        )

        started = time.perf_counter()
        embedder = embedder_loader()
        logger.info("Embedding model loaded in %.1fs", time.perf_counter() - started)

        started = time.perf_counter()
        classifier = classifier_loader()
        # A failure here stops the process: no model is better than a wrong one.
        check_classifier(classifier, embedder)
        logger.info(
            "Classifier %s version %s (%s) loaded in %.1fs",
            classifier.name,
            classifier.version,
            f"alias '{classifier.loaded_from_alias}'"
            if classifier.loaded_from_alias
            else "pinned by number",
            time.perf_counter() - started,
        )

        # The classifier names the batch run it was trained on. Loading the
        # catalog of that same run keeps the two released as one unit.
        started = time.perf_counter()
        catalog = catalog_loader(classifier.tags["catalog_run_id"])
        check_catalog(catalog, embedder)
        logger.info(
            "Catalog of run %s loaded in %.1fs: %d products, %.0f MB of vectors",
            catalog.run_id,
            time.perf_counter() - started,
            len(catalog.products),
            catalog.vectors.nbytes / 1e6,
        )

        started = time.perf_counter()
        warm_up(embedder, classifier, catalog)
        logger.info("Warm-up request done in %.2fs", time.perf_counter() - started)

        app.state.embedder = embedder
        app.state.classifier = classifier
        app.state.catalog = catalog
        app.state.inference_threads = threads
        app.state.inference_concurrency = int(limiter.total_tokens)
        app.state.started_at = datetime.now(UTC)
        metrics.model_info.labels(
            classifier_version=classifier.version,
            embedding_model_revision=embedder.params.model_revision,
            catalog_run_id=catalog.run_id,
        ).set(1)
        app.state.ready = True
        yield
        # Runs once, after the last request, when the process is asked to stop.
        app.state.ready = False
        logger.info("Shutting down")

    app = FastAPI(title="Product embedding service", lifespan=lifespan)
    app.state.ready = False
    # Requests that are inside the model endpoints right now.
    app.state.admitted = 0
    app.state.connections = ConnectionAges(
        setting(CONNECTION_MAX_AGE_ENV, DEFAULT_CONNECTION_MAX_AGE)
    )

    # The door of the model endpoints. It runs on the event loop before a
    # request joins the queue of the models, so refusing costs no model time,
    # and the count needs no lock: only one thread ever changes it.
    async def admit(request: Request) -> AsyncIterator[None]:
        state = request.app.state
        if state.admitted >= state.queue_limit:
            request.state.refused = True
            raise HTTPException(
                status_code=503,
                detail="The service is busy. Try again shortly.",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
        state.admitted += 1
        try:
            yield
        finally:
            state.admitted -= 1

    model_endpoint = [Depends(admit)]

    # Every request to a model endpoint is counted and timed here, around the
    # endpoint. The label is the route ("/predict"), never the raw path: a
    # label value creates a time series, and paths that do not exist would
    # create one each.
    @app.middleware("http")
    async def measure(request: Request, call_next: Callable) -> Response:
        if request.url.path in UNMEASURED_PATHS:
            return await call_next(request)
        metrics.in_progress.inc()
        started = time.perf_counter()
        status = 500  # what the client gets when the endpoint raises
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            route_label = route.path if route is not None else "unmatched"
            metrics.in_progress.dec()
            metrics.requests.labels(route=route_label, status=str(status)).inc()
            # A refused request is counted (status 503) but not timed: it
            # takes a millisecond, and many of them would make the service
            # look fast exactly when it is turning callers away.
            if not getattr(request.state, "refused", False):
                metrics.duration.labels(route=route_label).observe(time.perf_counter() - started)

    # Ends a connection that has been open long enough, by saying so in the
    # answer. The caller then connects again and the Service chooses a pod
    # again, so pods that were added since get their share.
    @app.middleware("http")
    async def retire_connection(request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        if request.app.state.connections.should_close(request.client):
            response.headers["Connection"] = "close"
            metrics.connections_closed.inc()
        return response

    # The four endpoints below are "async def": they run on the event loop
    # and never wait in the queue of the model endpoints, so they stay fast
    # while the service is busy.

    # What Prometheus reads. The answer is plain text, one line per value.
    @app.get("/metrics", include_in_schema=False)
    async def metrics_page() -> Response:
        """Current values of the metrics, in the Prometheus text format."""
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    # Liveness: "is the process responsive?" It must not touch the models: a
    # slow model under load would fail this check and get the pod restarted.
    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """The process is up and able to answer."""
        return {"status": "ok"}

    # Readiness: "can this process answer correctly now?" True only after
    # everything is loaded, checked and warmed up.
    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        """Startup has finished and requests can be served."""
        if request.app.state.ready:
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "not ready"}, status_code=503)

    @app.get("/info")
    async def info(request: Request) -> InfoResponse:
        """What this process loaded at startup."""
        embedder: Embedder = request.app.state.embedder
        classifier: LoadedClassifier = request.app.state.classifier
        catalog: Catalog = request.app.state.catalog
        return InfoResponse(
            classifier=ClassifierInfo(
                name=classifier.name,
                version=classifier.version,
                loaded_from_alias=classifier.loaded_from_alias,
                git_commit=classifier.tags.get("git_commit"),
                data_content_sha256=classifier.tags.get("data_content_sha256"),
            ),
            catalog=CatalogInfo(run_id=catalog.run_id, products=len(catalog.products)),
            embedding_model=EmbeddingModelInfo(
                name=embedder.params.model_name, revision=embedder.params.model_revision
            ),
            text_template_version=TEXT_TEMPLATE_VERSION,
            inference_threads=request.app.state.inference_threads,
            inference_concurrency=request.app.state.inference_concurrency,
            inference_queue_limit=request.app.state.queue_limit,
            connection_max_age_seconds=request.app.state.connections.max_age,
            started_at=request.app.state.started_at,
        )

    # The model endpoints are plain "def": the model call is CPU work, and
    # FastAPI runs plain functions in the thread pool, so the event loop
    # stays free to answer the health endpoints.
    @app.post("/embed", dependencies=model_endpoint)
    def embed(product: ProductText, request: Request) -> EmbedResponse:
        """Return the vector of one product text."""
        embedder: Embedder = request.app.state.embedder
        vector = embed_product(request, product)
        return EmbedResponse(
            embedding=vector.tolist(),
            dimension=len(vector),
            embedding_model_revision=embedder.params.model_revision,
            text_template_version=TEXT_TEMPLATE_VERSION,
        )

    @app.post("/predict", dependencies=model_endpoint)
    def predict(product: ProductText, request: Request) -> PredictResponse:
        """Suggest a product category for one product text."""
        classifier: LoadedClassifier = request.app.state.classifier
        scores = classifier.top_categories(embed_product(request, product), TOP_CATEGORIES)
        (category, probability), rest = scores[0], scores[1:]
        return PredictResponse(
            category=category,
            probability=probability,
            alternatives=[CategoryScore(category=c, probability=p) for c, p in rest],
            classifier_version=classifier.version,
        )

    @app.post("/similar", dependencies=model_endpoint)
    def similar(query: SimilarRequest, request: Request) -> SimilarResponse:
        """Return the catalog products most similar to one product text."""
        catalog: Catalog = request.app.state.catalog
        hits = catalog.search(embed_product(request, query), query.limit)
        results = []
        for row, score in hits:
            product = catalog.products.iloc[row]
            results.append(
                SimilarProduct(
                    product_id=str(product["product_id"]),
                    name=str(product["name"]),
                    product_type=str(product["product_type"]),
                    score=score,
                )
            )
        return SimilarResponse(results=results, catalog_run_id=catalog.run_id)

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
