"""The embedding model, called the same way by the batch job and the service.

Catalog vectors (batch job) and query vectors (service) are only comparable
if both come from the same model commit with the same settings, so there is
exactly one place that loads the model and one place that calls it.
"""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from embedding_service.config import EmbeddingParams


def set_inference_threads(count: int | None) -> int:
    """Set how many CPU threads one model call may use; return the value in effect.

    By default torch picks a thread count from the cores of the machine. In
    a container that is the whole node, not the CPU limit of the container.

    This covers torch only. numpy, scipy and scikit-learn have thread pools of
    their own; the service limits those before they are loaded (see
    embedding_service/service/__init__.py).
    """
    if count is not None:
        torch.set_num_threads(count)
    return torch.get_num_threads()


class Embedder:
    """A loaded embedding model together with the settings it is called with."""

    def __init__(self, model: SentenceTransformer, params: EmbeddingParams) -> None:
        self._model = model
        self.params = params

    @classmethod
    def load(cls, params: EmbeddingParams) -> Embedder:
        """Load the pinned model on CPU, as production will run it."""
        model = SentenceTransformer(params.model_name, revision=params.model_revision, device="cpu")
        return cls(model, params)

    @property
    def dimension(self) -> int:
        return int(self._model.get_embedding_dimension())

    @property
    def max_seq_length(self) -> int:
        return int(self._model.max_seq_length)

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Encode texts into a float32 matrix with one row per text."""
        vectors = self._model.encode(
            texts,
            batch_size=self.params.batch_size,
            normalize_embeddings=self.params.normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vectors, dtype=np.float32)
