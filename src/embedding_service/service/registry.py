"""Loads the released classifier from the MLflow model registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient

from embedding_service.config import load_params
from embedding_service.embedder import Embedder
from embedding_service.text import TEXT_TEMPLATE_VERSION
from embedding_service.tracking import CHAMPION_ALIAS, connect


@dataclass(frozen=True)
class LoadedClassifier:
    """A classifier in memory, with the registry record it was loaded from."""

    name: str
    version: str
    # The alias that pointed to this version at load time. It may have moved since.
    loaded_from_alias: str
    tags: dict[str, str]
    model: Any

    def top_categories(self, vector: np.ndarray, count: int) -> list[tuple[str, float]]:
        """The most likely categories for one vector, best first."""
        probabilities = self.model.predict_proba(vector.reshape(1, -1))[0]
        best = np.argsort(probabilities)[::-1][:count]
        return [(str(self.model.classes_[i]), float(probabilities[i])) for i in best]


def load_classifier(alias: str = CHAMPION_ALIAS) -> LoadedClassifier:
    """Resolve the alias to a version number once, then load exactly that version."""
    name = load_params().mlflow.registered_model_name
    connect()
    record = MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.sklearn.load_model(f"models:/{name}/{record.version}")
    return LoadedClassifier(
        name=name,
        version=str(record.version),
        loaded_from_alias=alias,
        tags=dict(record.tags),
        model=model,
    )


def check_lineage(owner: str, built_with: dict[str, str], embedder: Embedder) -> None:
    """Fail when something was built with another embedding model or text template."""
    expected = {
        "embedding_model_name": embedder.params.model_name,
        "embedding_model_revision": embedder.params.model_revision,
        "text_template_version": TEXT_TEMPLATE_VERSION,
    }
    mismatches = [
        f"{key}: built with {built_with.get(key)!r}, service uses {value!r}"
        for key, value in expected.items()
        if built_with.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(f"{owner} does not match this service. " + "; ".join(mismatches))


def check_classifier(classifier: LoadedClassifier, embedder: Embedder) -> None:
    """Refuse a classifier that was trained on vectors this service does not build."""
    check_lineage(f"{classifier.name} version {classifier.version}", classifier.tags, embedder)
