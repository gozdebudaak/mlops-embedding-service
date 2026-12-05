"""Real-time inference API.

The process has two phases. Startup is slow and happens once: the embedding
model is loaded into memory. After that every request is fast, because it
only runs the model that is already loaded.

Run with: uv run uvicorn embedding_service.service.app:app --port 8000
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from embedding_service.config import load_params
from embedding_service.embedder import Embedder
from embedding_service.service.schemas import EmbedResponse, ProductText
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text

logger = logging.getLogger("embedding_service.service")


def load_embedder() -> Embedder:
    """Load the embedding model pinned in params.yaml."""
    return Embedder.load(load_params().embedding)


def create_app(embedder_loader: Callable[[], Embedder] = load_embedder) -> FastAPI:
    """Build the application. Tests pass a loader that returns a fake model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once, before the first request is accepted.
        started = time.perf_counter()
        app.state.embedder = embedder_loader()
        logger.info("Embedding model loaded in %.1fs", time.perf_counter() - started)
        yield
        # Runs once, after the last request, when the process is asked to stop.
        logger.info("Shutting down")

    app = FastAPI(title="Product embedding service", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """The process is up and able to answer."""
        return {"status": "ok"}

    # Plain "def", not "async def": the model call is CPU work, and FastAPI
    # runs plain functions in a worker thread so the event loop stays free.
    @app.post("/embed")
    def embed(product: ProductText, request: Request) -> EmbedResponse:
        """Return the vector of one product text."""
        embedder: Embedder = request.app.state.embedder
        text = build_text(product.name, product.description)
        vector = embedder.encode([text])[0]
        return EmbedResponse(
            embedding=vector.tolist(),
            dimension=len(vector),
            embedding_model_revision=embedder.params.model_revision,
            text_template_version=TEXT_TEMPLATE_VERSION,
        )

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
