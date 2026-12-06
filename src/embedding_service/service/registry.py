"""Loads the released classifier from the MLflow model registry."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient

from embedding_service.config import load_params
from embedding_service.embedder import Embedder
from embedding_service.text import TEXT_TEMPLATE_VERSION
from embedding_service.tracking import CHAMPION_ALIAS, connect

# A version number of the registered model. When it is set, the service loads
# exactly that version and does not read the alias. The Helm chart sets it, so
# that which model runs is part of the release and not decided by each pod at
# the moment it happens to start.
MODEL_VERSION_ENV = "MODEL_VERSION"


@dataclass(frozen=True)
class LoadedClassifier:
    """A classifier in memory, with the registry record it was loaded from."""

    name: str
    version: str
    # The alias that pointed to this version at load time (it may have moved
    # since), or None when the version was given by number.
    loaded_from_alias: str | None
    tags: dict[str, str]
    model: Any

    def top_categories(self, vector: np.ndarray, count: int) -> list[tuple[str, float]]:
        """The most likely categories for one vector, best first."""
        probabilities = self.model.predict_proba(vector.reshape(1, -1))[0]
        best = np.argsort(probabilities)[::-1][:count]
        return [(str(self.model.classes_[i]), float(probabilities[i])) for i in best]


def load_classifier(alias: str = CHAMPION_ALIAS, version: str | None = None) -> LoadedClassifier:
    """Load one version of the registered model.

    With a version number (the argument, or MODEL_VERSION in the environment)
    exactly that version is loaded. Without one, the alias is resolved to a
    version number once, and that version is loaded.
    """
    name = load_params().mlflow.registered_model_name
    connect()
    client = MlflowClient()
    version = version or os.environ.get(MODEL_VERSION_ENV) or None
    if version:
        record = client.get_model_version(name, version)
        loaded_from_alias = None
    else:
        record = client.get_model_version_by_alias(name, alias)
        loaded_from_alias = alias
    model = mlflow.sklearn.load_model(f"models:/{name}/{record.version}")
    return LoadedClassifier(
        name=name,
        version=str(record.version),
        loaded_from_alias=loaded_from_alias,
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
