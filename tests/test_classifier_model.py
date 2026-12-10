import dataclasses
import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from embedding_service.classifier_model import train_classifier, training_key
from embedding_service.config import load_params
from embedding_service.lakehouse import RemoteRun
from embedding_service.pipeline import train_on_databricks
from embedding_service.pipeline.promote import promote
from embedding_service.pipeline.promote_on_databricks import describe
from embedding_service.tables import INPUT_PROPERTY

ROOT = Path(__file__).parents[1]
PARAMS = load_params(ROOT / "params.yaml")
EMBEDDINGS = "workspace.embedding_service.product_embeddings"
PRODUCTS = "workspace.embedding_service.products"
MODEL = "workspace.embedding_service.product_category_classifier"
EXPERIMENT = "/Users/someone/embedding-service/product-embeddings"
GIT = {"commit": "abc1234def", "dirty": "false"}
MADE_FROM = {
    INPUT_PROPERTY: "f" * 64,
    "embedding_service.model_name": PARAMS.embedding.model_name,
    "embedding_service.model_revision": PARAMS.embedding.model_revision,
    "embedding_service.dimension": "4",
    "embedding_service.text_template_version": "v1",
    "embedding_service.source_version": "2",
    "embedding_service.source_content_sha256": "c" * 64,
}


def labelled_vectors() -> pd.DataFrame:
    """Three categories that are easy to tell apart, and one with too few products."""
    random = np.random.default_rng(0)
    rows = []
    for index, (label, count) in enumerate(
        {"Dress": 60, "Socks": 60, "Hat": 60, "Rare": 5}.items()
    ):
        center = np.eye(4, dtype=np.float32)[index]
        for _ in range(count):
            vector = center + random.normal(0, 0.05, 4).astype(np.float32)
            rows.append({"product_id": f"{len(rows):04d}", "embedding": vector, "label": label})
    return pd.DataFrame(rows)


class Answer:
    def __init__(self, rows: list[dict] | None = None, frame: pd.DataFrame | None = None) -> None:
        self.rows, self.frame = rows or [], frame

    def collect(self) -> list[dict]:
        return self.rows

    def toPandas(self) -> pd.DataFrame:  # noqa: N802 - the name Spark uses
        return self.frame


class FakeSpark:
    """An embeddings table at version 3 that answers the statements the task sends."""

    def __init__(self, made_from: dict[str, str] | None = None) -> None:
        self.made_from = made_from or MADE_FROM
        self.statements: list[str] = []

    def sql(self, statement: str) -> Answer:
        self.statements.append(statement)
        if statement.startswith("SHOW TBLPROPERTIES"):
            return Answer(rows=[{"key": k, "value": v} for k, v in self.made_from.items()])
        if statement.startswith("DESCRIBE HISTORY"):
            return Answer(rows=[{"version": 3}])
        if statement.startswith("SELECT e.product_id"):
            return Answer(frame=labelled_vectors())
        raise AssertionError(f"Unexpected statement: {statement}")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One real training run against an MLflow store in a temporary folder."""
    folder = tmp_path_factory.mktemp("mlflow")
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{folder}/mlflow.db")
    mlflow.create_experiment(EXPERIMENT, artifact_location=(folder / "artifacts").as_uri())
    spark = FakeSpark()
    tables: list[tuple[str, int]] = []

    def record(sources: list[tuple[str, int]]) -> str:
        tables.extend(sources)
        return "recorded"

    result = train_classifier(spark, PARAMS, EXPERIMENT, GIT, record_tables=record)
    yield {"result": result, "spark": spark, "tables": tables, "client": MlflowClient()}
    mlflow.set_tracking_uri(before)


def test_the_key_changes_with_the_vectors_and_the_parameters():
    key = training_key("a" * 64, PARAMS.classifier)

    assert key == training_key("a" * 64, PARAMS.classifier)
    assert key != training_key("b" * 64, PARAMS.classifier)
    assert key != training_key("a" * 64, dataclasses.replace(PARAMS.classifier, c=1.0))


def test_the_run_registers_a_candidate_with_its_lineage(trained):
    result, client = trained["result"], trained["client"]

    assert (result["skipped"], result["model"], result["version"]) == (False, MODEL, "1")
    assert str(client.get_model_version_by_alias(MODEL, "candidate").version) == "1"
    tags = client.get_model_version(MODEL, "1").tags
    assert tags["embeddings_table"] == EMBEDDINGS and tags["embeddings_version"] == "3"
    assert tags["products_table"] == PRODUCTS and tags["products_version"] == "2"
    assert tags["embeddings_input_sha256"] == "f" * 64
    assert tags["git_commit"] == "abc1234def"
    assert tags["training_key"] == training_key("f" * 64, PARAMS.classifier)

    # The rare category is left out; the three others are told apart.
    metrics = result["metrics"]
    assert (metrics["classes"], metrics["excluded_rare_rows"]) == (3, 5)
    assert metrics["accuracy"] == 1.0
    assert client.get_run(result["run_id"]).data.metrics["accuracy"] == 1.0
    assert result["experiment"] == "product-embeddings"
    assert result["machine"]["cpus"] >= 1


def test_both_tables_are_read_at_one_version(trained):
    query = next(s for s in trained["spark"].statements if s.startswith("SELECT e.product_id"))

    assert f"FROM {EMBEDDINGS} VERSION AS OF 3 AS e" in query
    # The products at the version the vectors were made from, not the latest.
    assert f"JOIN {PRODUCTS} VERSION AS OF 2 AS p" in query
    assert "p.product_type AS label" in query
    assert trained["tables"] == [(EMBEDDINGS, 3), (PRODUCTS, 2)]


def test_the_same_input_again_registers_nothing(trained):
    spark = FakeSpark()

    result = train_classifier(spark, PARAMS, EXPERIMENT, GIT, record_tables=lambda sources: "")

    assert result == {
        "skipped": True,
        "model": MODEL,
        "version": "1",
        "training_key": trained["result"]["training_key"],
    }
    # Decided from the properties of the table: no vector was read.
    assert not any(statement.startswith("SELECT") for statement in spark.statements)
    assert len(trained["client"].search_model_versions(f"name='{MODEL}'")) == 1


def test_vectors_of_another_model_are_refused(trained):
    spark = FakeSpark({**MADE_FROM, "embedding_service.model_revision": "0" * 40})

    with pytest.raises(RuntimeError, match="built with another model"):
        train_classifier(spark, PARAMS, EXPERIMENT, GIT)


def test_promotion_moves_only_the_champion(trained):
    client = trained["client"]

    message = promote(client, MODEL, command="make dbx-promote")

    assert message == f"{MODEL}: 'champion' now points to version 1 (was None)"
    shown = describe(client, MODEL)
    assert "version 1  embeddings v3, products v2, commit abc1234  <- candidate, champion" in shown


def test_only_scikit_learn_is_added_to_the_environment():
    lines = train_on_databricks.job_dependencies()

    assert len(lines) == 1 and lines[0].startswith("scikit-learn==")
    assert not any("mlflow" in line for line in lines)


def test_the_entry_point_uses_the_marker_of_the_runner():
    path = ROOT / "jobs" / "train_classifier.py"
    spec = importlib.util.spec_from_file_location("train_classifier_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.MARKER == train_on_databricks.MARKER


def test_the_report_shows_the_metrics_to_compare(trained):
    run = RemoteRun("SUCCESS", "", "", 0, 2, 60)

    text = train_on_databricks.report(run, trained["result"])

    assert f"{MODEL} version 1, alias 'candidate'" in text
    assert (
        "Trained on version 3 of the embeddings table and version 2 of the product table." in text
    )
    assert "accuracy 1.000000, macro F1 1.000000 (3 classes, 144 train rows, 36 test rows" in text
    assert "Tables as inputs of the run: recorded" in text
    skipped = {"skipped": True, "model": MODEL, "version": "1", "training_key": "f" * 64}
    assert "nothing trained, no new version" in train_on_databricks.report(run, skipped)
