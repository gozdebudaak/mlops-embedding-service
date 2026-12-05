"""Real-time inference API.

The process has two phases. Startup is slow and happens once: the embedding
model and the released classifier are loaded into memory. After that every
request is fast, because it only runs the models that are already loaded.

Run with: uv run uvicorn embedding_service.service.app:app --port 8000
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import numpy as np
from fastapi import FastAPI, Request

from embedding_service.config import load_params
from embedding_service.embedder import Embedder
from embedding_service.service.registry import LoadedClassifier, check_compatible, load_classifier
from embedding_service.service.schemas import (
    CategoryScore,
    ClassifierInfo,
    EmbeddingModelInfo,
    EmbedResponse,
    InfoResponse,
    PredictResponse,
    ProductText,
)
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text

logger = logging.getLogger("embedding_service.service")

# Categories returned by /predict: the best one plus two alternatives.
TOP_CATEGORIES = 3


def load_embedder() -> Embedder:
    """Load the embedding model pinned in params.yaml."""
    return Embedder.load(load_params().embedding)


def embed_product(request: Request, product: ProductText) -> np.ndarray:
    """Build the model input like the batch job does and return its vector."""
    embedder: Embedder = request.app.state.embedder
    return embedder.encode([build_text(product.name, product.description)])[0]


def create_app(
    embedder_loader: Callable[[], Embedder] = load_embedder,
    classifier_loader: Callable[[], LoadedClassifier] = load_classifier,
) -> FastAPI:
    """Build the application. Tests pass loaders that return fake models."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once, before the first request is accepted.
        started = time.perf_counter()
        embedder = embedder_loader()
        logger.info("Embedding model loaded in %.1fs", time.perf_counter() - started)

        started = time.perf_counter()
        classifier = classifier_loader()
        # A failure here stops the process: no model is better than a wrong one.
        check_compatible(classifier, embedder)
        logger.info(
            "Classifier %s version %s (alias '%s') loaded in %.1fs",
            classifier.name,
            classifier.version,
            classifier.loaded_from_alias,
            time.perf_counter() - started,
        )

        app.state.embedder = embedder
        app.state.classifier = classifier
        app.state.started_at = datetime.now(UTC)
        yield
        # Runs once, after the last request, when the process is asked to stop.
        logger.info("Shutting down")

    app = FastAPI(title="Product embedding service", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """The process is up and able to answer."""
        return {"status": "ok"}

    @app.get("/info")
    def info(request: Request) -> InfoResponse:
        """What this process loaded at startup."""
        embedder: Embedder = request.app.state.embedder
        classifier: LoadedClassifier = request.app.state.classifier
        return InfoResponse(
            classifier=ClassifierInfo(
                name=classifier.name,
                version=classifier.version,
                loaded_from_alias=classifier.loaded_from_alias,
                git_commit=classifier.tags.get("git_commit"),
                data_content_sha256=classifier.tags.get("data_content_sha256"),
            ),
            embedding_model=EmbeddingModelInfo(
                name=embedder.params.model_name, revision=embedder.params.model_revision
            ),
            text_template_version=TEXT_TEMPLATE_VERSION,
            started_at=request.app.state.started_at,
        )

    # Plain "def", not "async def": the model call is CPU work, and FastAPI
    # runs plain functions in a worker thread so the event loop stays free.
    @app.post("/embed")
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

    @app.post("/predict")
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

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
