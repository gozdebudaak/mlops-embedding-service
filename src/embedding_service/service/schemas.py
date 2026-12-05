"""Request and response bodies of the inference API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, StringConstraints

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
