"""Request and response bodies of the inference API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

# Length limits keep one request from holding a CPU core for long. The model
# reads at most 256 tokens anyway; longer text is cut off silently.
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Description = Annotated[str, StringConstraints(max_length=5000)]


class ProductText(BaseModel):
    """The text of one product, in the same two fields the batch job reads."""

    name: Name
    description: Description | None = None


class EmbedResponse(BaseModel):
    embedding: list[float]
    dimension: int
    # A vector is only comparable with vectors built the same way, so the
    # response names the model commit and the text template that produced it.
    embedding_model_revision: str
    text_template_version: str


class CategoryScore(BaseModel):
    category: str
    probability: float


class PredictResponse(BaseModel):
    category: str
    probability: float
    # The next most likely categories, for a caller that shows suggestions.
    alternatives: list[CategoryScore]
    # Which registered model version gave this answer.
    classifier_version: str


class SimilarRequest(ProductText):
    """A product text and how many similar catalog products to return."""

    limit: int = Field(default=5, ge=1, le=50)


class SimilarProduct(BaseModel):
    product_id: str
    name: str
    product_type: str
    # Cosine similarity between the query and this product, 1.0 is identical.
    score: float


class SimilarResponse(BaseModel):
    results: list[SimilarProduct]
    # The batch run whose vectors were searched.
    catalog_run_id: str


class ClassifierInfo(BaseModel):
    name: str
    version: str
    # None when the version was pinned by number (MODEL_VERSION).
    loaded_from_alias: str | None
    git_commit: str | None
    data_content_sha256: str | None


class EmbeddingModelInfo(BaseModel):
    name: str
    revision: str


class CatalogInfo(BaseModel):
    run_id: str
    products: int


class InfoResponse(BaseModel):
    """What this process loaded at startup. It does not change until a restart."""

    classifier: ClassifierInfo
    catalog: CatalogInfo
    embedding_model: EmbeddingModelInfo
    text_template_version: str
    # CPU threads one request may use, in every numeric library.
    inference_threads: int
    # Requests that may run in the models at the same time.
    inference_concurrency: int
    # Requests taken in at the same time; one more is refused with 503.
    inference_queue_limit: int
    # Seconds after which a connection is ended with "Connection: close".
    connection_max_age_seconds: int
    started_at: datetime
