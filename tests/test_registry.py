from pathlib import Path

import pytest

from embedding_service.service import registry


class FakeRecord:
    def __init__(self, version: str) -> None:
        self.version = version
        self.tags = {"catalog_run_id": "run-1"}


class FakeRegistryClient:
    """Version 3 is the champion; version 4 exists but has no alias."""

    asked: list[tuple[str, str]] = []

    def get_model_version(self, name: str, version: str) -> FakeRecord:
        self.asked.append(("version", version))
        return FakeRecord(version)

    def get_model_version_by_alias(self, name: str, alias: str) -> FakeRecord:
        self.asked.append(("alias", alias))
        return FakeRecord("3")


@pytest.fixture
def fake_registry(monkeypatch: pytest.MonkeyPatch) -> type[FakeRegistryClient]:
    FakeRegistryClient.asked = []
    monkeypatch.setattr(registry, "MlflowClient", FakeRegistryClient)
    monkeypatch.setattr(registry, "connect", lambda: None)
    monkeypatch.setattr(registry.mlflow.sklearn, "load_model", lambda uri: uri)
    monkeypatch.delenv(registry.MODEL_VERSION_ENV, raising=False)
    return FakeRegistryClient


def test_without_a_pinned_version_the_alias_decides(fake_registry) -> None:
    loaded = registry.load_classifier()

    assert loaded.version == "3"
    assert loaded.loaded_from_alias == "champion"
    assert fake_registry.asked == [("alias", "champion")]


def test_a_pinned_version_is_loaded_without_reading_the_alias(
    fake_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(registry.MODEL_VERSION_ENV, "4")

    loaded = registry.load_classifier()

    assert loaded.version == "4"
    assert loaded.loaded_from_alias is None
    assert loaded.model.endswith("/4")
    assert fake_registry.asked == [("version", "4")]


def test_an_empty_setting_counts_as_not_pinned(
    fake_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(registry.MODEL_VERSION_ENV, "")

    assert registry.load_classifier().loaded_from_alias == "champion"


class NoRegistry:
    """Stands in for the MLflow client where the registry must not be called."""

    def __init__(self) -> None:
        raise AssertionError("the registry was called")


@pytest.fixture
def model_store(monkeypatch: pytest.MonkeyPatch, fake_s3, published) -> None:
    """The service is pointed at the store, where version 3 is published."""
    monkeypatch.setenv(registry.MODEL_VERSION_ENV, "3")
    monkeypatch.setattr(registry, "released_location", lambda version=None: published)
    monkeypatch.setattr(registry, "s3_client", lambda: fake_s3)
    monkeypatch.setattr(registry, "MlflowClient", NoRegistry)
    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "load_model",
        lambda folder: sorted(path.name for path in Path(folder).iterdir()),
    )


def test_with_a_model_store_the_registry_is_not_called(model_store) -> None:
    loaded = registry.load_classifier()

    assert loaded.version == "3"
    assert loaded.loaded_from_alias is None
    assert loaded.tags == {"catalog_run_id": "run-1"}
    # The model is read from the downloaded folder of the classifier.
    assert loaded.model == ["MLmodel", "model.skops"]


def test_only_the_classifier_is_downloaded_for_the_classifier(model_store, fake_s3) -> None:
    registry.load_classifier()

    assert sorted(fake_s3.downloads) == [
        "releases/classifier/3/classifier/MLmodel",
        "releases/classifier/3/classifier/model.skops",
    ]
