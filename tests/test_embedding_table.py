import dataclasses
import importlib.util
import json
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embedding_service import embedding_table
from embedding_service.config import load_params
from embedding_service.embedding_table import (
    VERIFIED_PROPERTY,
    embed_products,
    input_key,
    library_label,
)
from embedding_service.lakehouse import RemoteRun
from embedding_service.pipeline.compare_embeddings import compare
from embedding_service.pipeline.embed_on_databricks import (
    MARKER,
    embed,
    job_dependencies,
    project_files,
    report,
)
from embedding_service.tables import CONTENT_PROPERTY, INPUT_PROPERTY, LANDED_PROPERTY
from embedding_service.text import TEXT_TEMPLATE_VERSION

ROOT = Path(__file__).parents[1]
PARAMS = load_params(ROOT / "params.yaml")
SOURCE = "workspace.embedding_service.products"
TARGET = "workspace.embedding_service.product_embeddings"
PRODUCTS = pd.DataFrame(
    {
        "product_id": ["0101", "0102", "0103"],
        "name": ["Strap top", "Jeans", "Socks"],
        "description": ["Jersey top.", "Five pockets.", None],
    }
)


class Answer:
    """What spark.sql returns: rows to collect, or a table to turn into pandas."""

    def __init__(self, rows: list[dict] | None = None, frame: pd.DataFrame | None = None) -> None:
        self.rows, self.frame = rows or [], frame

    def collect(self) -> list[dict]:
        return self.rows

    def toPandas(self) -> pd.DataFrame:  # noqa: N802 - the name Spark uses
        return self.frame


class FakeSpark:
    """Two tables in memory that answer the statements the job sends."""

    def __init__(self) -> None:
        self.tables = {
            SOURCE: {"version": 2, "properties": {CONTENT_PROPERTY: "abc123"}, "rows": 3}
        }
        self.statements: list[str] = []
        self.catalog = self

    def tableExists(self, table: str) -> bool:  # noqa: N802 - the name Spark uses
        return table in self.tables

    def sql(self, statement: str) -> Answer:
        self.statements.append(statement)
        table = next((name for name in sorted(self.tables, reverse=True) if name in statement), "")
        if statement.startswith("CREATE OR REPLACE TABLE"):
            old = self.tables.get(TARGET)
            pairs = statement.split("TBLPROPERTIES (")[1].split(") AS SELECT")[0].split(", ")
            listed = dict(pair.replace("'", "").split(" = ") for pair in pairs)
            landed = pd.read_parquet(listed[LANDED_PROPERTY])
            self.tables[TARGET] = {
                "version": old["version"] + 1 if old else 0,
                "properties": listed,
                "rows": len(landed),
                "vectors": landed,
            }
            return Answer()
        if statement.startswith("ALTER TABLE"):
            pair = statement.split("TBLPROPERTIES (")[1].rstrip(")").replace("'", "")
            key, value = pair.split(" = ")
            self.tables[table]["properties"][key] = value
            self.tables[table]["version"] += 1
            return Answer()
        if statement.startswith("SELECT product_id, embedding"):
            return Answer(
                frame=self.tables[table]["vectors"].head(int(statement.split(" LIMIT ")[1]))
            )
        if statement.startswith("SHOW TBLPROPERTIES"):
            pairs = self.tables[table]["properties"].items()
            return Answer(rows=[{"key": key, "value": value} for key, value in pairs])
        if statement.startswith("DESCRIBE HISTORY"):
            return Answer(rows=[{"version": self.tables[table]["version"]}])
        if statement.startswith("SELECT count(*)"):
            return Answer(rows=[{"n": self.tables[table]["rows"]}])
        if statement.startswith("SELECT product_id, name, description"):
            limit = statement.split(" LIMIT ")[1] if " LIMIT " in statement else len(PRODUCTS)
            return Answer(frame=PRODUCTS.head(int(limit)))
        raise AssertionError(f"Unexpected statement: {statement}")


class FakeEmbedder:
    calls = 0

    def __init__(self, params) -> None:
        FakeEmbedder.calls += 1

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[len(text), 1.0] for text in texts], dtype=np.float32)


@pytest.fixture(autouse=True)
def no_calls():
    FakeEmbedder.calls = 0


def test_the_key_changes_with_the_data_the_model_and_the_text_template():
    key = input_key("abc", PARAMS.embedding, "v1")
    other_model = dataclasses.replace(PARAMS.embedding, model_revision="0" * 40)

    assert key == input_key("abc", PARAMS.embedding, "v1")
    assert len({key, input_key("abd", PARAMS.embedding, "v1")}) == 2
    assert len({key, input_key("abc", other_model, "v1")}) == 2
    assert len({key, input_key("abc", PARAMS.embedding, "v2")}) == 2
    # The batch size changes the speed, not the vectors.
    assert key == input_key("abc", dataclasses.replace(PARAMS.embedding, batch_size=8), "v1")


def test_a_sample_has_a_key_of_its_own_and_the_whole_table_keeps_its_key():
    whole = input_key("abc", PARAMS.embedding, "v1")

    # Keys written before samples existed still match: nothing is embedded again.
    assert whole == input_key("abc", PARAMS.embedding, "v1", max_products=0)
    samples = {input_key("abc", PARAMS.embedding, "v1", size) for size in (2, 3)}
    assert len(samples | {whole}) == 3


def test_a_sample_embeds_the_first_products_and_is_not_embedded_again(tmp_path):
    spark = FakeSpark()

    first = embed_products(spark, PARAMS, FakeEmbedder, tmp_path, max_products=2)
    again = embed_products(spark, PARAMS, FakeEmbedder, tmp_path, max_products=2)

    assert (first["skipped"], first["rows"]) == (False, 2)
    reads = [s for s in spark.statements if s.startswith("SELECT product_id, name")]
    assert reads[0].endswith(" LIMIT 2")
    assert spark.tables[TARGET]["properties"]["embedding_service.max_products"] == "2"
    assert again["skipped"] is True and FakeEmbedder.calls == 1
    # The whole table is other output: asking for it embeds again.
    assert embed_products(spark, PARAMS, FakeEmbedder, tmp_path)["rows"] == 3


def test_the_job_writes_the_vectors_and_what_they_were_made_from(tmp_path):
    spark = FakeSpark()

    result = embed_products(spark, PARAMS, load_embedder=FakeEmbedder, volumes=tmp_path)

    key = input_key("abc123", PARAMS.embedding, TEXT_TEMPLATE_VERSION)
    landed = (
        tmp_path / "workspace/embedding_service/landing/product_embeddings" / key[:12]
    ) / "embeddings.parquet"
    written = pd.read_parquet(landed)
    assert list(written["product_id"]) == ["0101", "0102", "0103"]
    # "Strap top. Jersey top." has 22 characters: the text template was used.
    assert [list(vector) for vector in written["embedding"]] == [[22.0, 1.0], [20.0, 1.0], [5, 1]]

    # The products are read at one version, the one the properties name.
    assert any(f"FROM {SOURCE} VERSION AS OF 2 ORDER BY product_id" in s for s in spark.statements)
    table = spark.tables[TARGET]["properties"]
    assert table[INPUT_PROPERTY] == key
    assert table["embedding_service.source_version"] == "2"
    assert table["embedding_service.source_content_sha256"] == "abc123"
    assert table["embedding_service.model_revision"] == PARAMS.embedding.model_revision
    assert table["embedding_service.dimension"] == "2"
    assert "embedding_service.library.torch" in table
    assert result["skipped"] is False
    assert (result["rows"], result["dimension"], result["version"]) == (3, 2, 0)


def test_the_same_input_again_embeds_nothing(tmp_path):
    spark = FakeSpark()
    embed_products(spark, PARAMS, load_embedder=FakeEmbedder, volumes=tmp_path)

    result = embed_products(spark, PARAMS, load_embedder=FakeEmbedder, volumes=tmp_path)

    assert result["skipped"] is True
    assert result["version"] == 0
    assert FakeEmbedder.calls == 1


OTHER_LIBRARIES = {
    "torch": "9.0",
    "sentence-transformers": "9.0",
    "transformers": "9",
    "numpy": "9",
}


def test_the_same_libraries_do_not_load_the_model_to_check(tmp_path):
    spark = FakeSpark()
    embed_products(spark, PARAMS, FakeEmbedder, tmp_path)

    again = embed_products(spark, PARAMS, FakeEmbedder, tmp_path)

    assert "verified" not in again
    assert FakeEmbedder.calls == 1
    assert not any(statement.startswith("ALTER") for statement in spark.statements)


def test_other_libraries_with_the_same_vectors_are_checked_once(tmp_path, monkeypatch):
    spark = FakeSpark()
    embed_products(spark, PARAMS, FakeEmbedder, tmp_path)
    monkeypatch.setattr(embedding_table, "library_versions", lambda: OTHER_LIBRARIES)

    upgraded = embed_products(spark, PARAMS, FakeEmbedder, tmp_path)

    check = upgraded["verified"]
    assert upgraded["skipped"] and check["parity"]
    assert check["compared"] == check["identical_rows"] == 3
    assert check["made_with"]["torch"] == metadata.version("torch")
    assert check["now"] == OTHER_LIBRARIES
    # The answer is kept on the table: a new version of it, the same vectors.
    kept = spark.tables[TARGET]["properties"]
    assert kept[VERIFIED_PROPERTY] == library_label(OTHER_LIBRARIES)
    assert upgraded["version"] == 1
    assert FakeEmbedder.calls == 2

    once_more = embed_products(spark, PARAMS, FakeEmbedder, tmp_path)

    assert "verified" not in once_more
    assert FakeEmbedder.calls == 2


class OtherVectors(FakeEmbedder):
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, len(text)] for text in texts], dtype=np.float32)


def test_other_libraries_with_other_vectors_fail_the_run(tmp_path, monkeypatch):
    spark = FakeSpark()
    embed_products(spark, PARAMS, FakeEmbedder, tmp_path)
    before = dict(spark.tables[TARGET]["properties"])
    monkeypatch.setattr(embedding_table, "library_versions", lambda: OTHER_LIBRARIES)

    with pytest.raises(RuntimeError, match="not the vectors this environment makes"):
        embed_products(spark, PARAMS, OtherVectors, tmp_path)

    # Nothing is replaced and nothing is marked as checked: the next run fails too.
    assert spark.tables[TARGET]["properties"] == before
    assert spark.tables[TARGET]["version"] == 0
    with pytest.raises(RuntimeError):
        embed_products(spark, PARAMS, OtherVectors, tmp_path)


def test_a_check_can_be_asked_for_and_leaves_the_table_alone(tmp_path):
    spark = FakeSpark()
    embed_products(spark, PARAMS, FakeEmbedder, tmp_path)

    asked = embed_products(spark, PARAMS, FakeEmbedder, tmp_path, verify=True)

    assert asked["verified"]["parity"]
    assert asked["verified"]["reason"] == "the libraries are the ones checked before"
    assert asked["version"] == 0
    assert VERIFIED_PROPERTY not in spark.tables[TARGET]["properties"]


def test_a_sample_is_checked_against_its_own_first_products(tmp_path, monkeypatch):
    spark = FakeSpark()
    embed_products(spark, PARAMS, FakeEmbedder, tmp_path, max_products=2)
    monkeypatch.setattr(embedding_table, "library_versions", lambda: OTHER_LIBRARIES)

    upgraded = embed_products(spark, PARAMS, FakeEmbedder, tmp_path, max_products=2)

    assert upgraded["verified"]["compared"] == 2 and upgraded["verified"]["parity"]


def test_new_products_are_embedded_again(tmp_path):
    spark = FakeSpark()
    embed_products(spark, PARAMS, load_embedder=FakeEmbedder, volumes=tmp_path)
    spark.tables[SOURCE]["properties"] = {CONTENT_PROPERTY: "def456"}

    result = embed_products(spark, PARAMS, load_embedder=FakeEmbedder, volumes=tmp_path)

    assert result["skipped"] is False
    assert result["version"] == 1
    assert FakeEmbedder.calls == 2


def test_an_empty_product_table_does_not_replace_the_vectors(tmp_path, monkeypatch):
    spark = FakeSpark()
    embed_products(spark, PARAMS, FakeEmbedder, tmp_path)
    before = dict(spark.tables[TARGET])
    # A load that deletes first and writes later, seen in between.
    monkeypatch.setitem(spark.tables[SOURCE], "rows", 0)
    monkeypatch.setattr(sys.modules[__name__], "PRODUCTS", PRODUCTS.head(0))

    with pytest.raises(RuntimeError, match="has no products at version 2"):
        embed_products(spark, PARAMS, FakeEmbedder, tmp_path)

    assert spark.tables[TARGET] == before and FakeEmbedder.calls == 1


def test_a_product_table_without_a_content_hash_is_refused(tmp_path):
    spark = FakeSpark()
    spark.tables[SOURCE]["properties"] = {}

    with pytest.raises(RuntimeError, match="has no content hash"):
        embed_products(spark, PARAMS, load_embedder=FakeEmbedder, volumes=tmp_path)


def test_the_job_adds_only_what_the_environment_lacks():
    lines = job_dependencies()

    assert lines[0] == "--extra-index-url https://download.pytorch.org/whl/cpu"
    names = [line.split("==")[0] for line in lines[1:]]
    assert names == ["sentence-transformers", "transformers", "torch"]
    # The CPU-only build, and nothing the platform already has.
    assert lines[-1].endswith("+cpu")
    assert not {"numpy", "pandas", "pyarrow"} & set(names)


def test_the_source_and_the_parameters_are_copied(monkeypatch):
    monkeypatch.chdir(ROOT)

    files = {file.as_posix() for file in project_files()}

    assert {
        "params.yaml",
        "src/embedding_service/embedder.py",
        "src/embedding_service/embedding_table.py",
        "src/embedding_service/tables.py",
        "src/embedding_service/text.py",
    } <= files
    assert all(file.endswith(".py") or file == "params.yaml" for file in files)


def test_the_entry_point_hands_over_to_the_package(tmp_path, capsys, monkeypatch):
    path = ROOT / "jobs" / "embed_products.py"
    spec = importlib.util.spec_from_file_location("embed_products_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(__import__("sys").modules, "pyspark", None)

    assert module.MARKER == MARKER
    # Without Spark the entry point stops at its import, before any work.
    arguments = ["--root", str(ROOT), "--result", str(tmp_path / "r")]
    monkeypatch.setattr(module.sys, "argv", ["embed_products.py", *arguments])
    with pytest.raises(ImportError):
        module.main()


class FakeLake:
    def __init__(self) -> None:
        self.parameters: list[str] = []

    def run_python_file(self, path, parameters, **options) -> RemoteRun:
        self.parameters = parameters
        return RemoteRun("SUCCESS", MARKER + '{"skipped": true}', "", 0, 2, 30)


def test_a_check_is_asked_for_with_a_flag_of_the_job():
    lake = FakeLake()

    embed(lake, PARAMS.databricks)
    assert "--verify" not in lake.parameters

    run, result = embed(lake, PARAMS.databricks, verify=True)
    assert lake.parameters[-1] == "--verify"
    assert result == {"skipped": True}


def test_the_report_names_the_version_and_the_speed():
    run = RemoteRun("SUCCESS", "", "", 0, 95, 140)
    result = {
        "skipped": False,
        "table": TARGET,
        "version": 0,
        "input_key": "f" * 64,
        "rows": 20000,
        "dimension": 384,
        "source_version": 2,
        "libraries": {"torch": "2.15.0+cpu"},
        "seconds": {"read": 3.1, "load_model": 4.2, "embed": 60.5, "write": 5.0},
        "products_per_second": 331,
    }

    text = report(run, json.loads(json.dumps(result)))

    assert "Run: SUCCESS (queue 0s, setup 95s, execution 140s)" in text
    assert f"{TARGET} is at version 0: 20000 rows, 384 dimensions" in text
    assert "embed 60.5s (331 products/s)" in text
    skipped = {"skipped": True, "table": TARGET, "version": 0, "input_key": "f" * 64}
    assert "nothing embedded" in report(run, skipped)
    assert "Checked" not in report(run, skipped)


def test_the_report_shows_a_check_of_the_vectors():
    run = RemoteRun("SUCCESS", "", "", 0, 95, 40)
    result = {
        "skipped": True,
        "table": TARGET,
        "version": 1,
        "input_key": "f" * 64,
        "verified": {
            "compared": 200,
            "identical_rows": 180,
            "max_abs_difference": 1.5e-07,
            "min_cosine": 1.0,
            "parity": True,
            "reason": "other libraries than the ones the vectors were made with",
            "made_with": {"torch": "2.15.0+cpu"},
            "now": {"torch": "2.16.0+cpu"},
        },
    }

    text = report(run, result)

    assert "version 1, nothing embedded" in text
    assert "Checked 200 products (other libraries than the ones the vectors were made with)" in text
    assert "lowest cosine 1.000000, largest difference 1.50e-07, 180 identical bit for bit" in text
    assert "Made with: torch 2.15.0+cpu" in text and "Now:       torch 2.16.0+cpu" in text


def test_vectors_are_compared_product_by_product():
    local_ids = pd.Series(["a", "b", "c"])
    local = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    # The other side holds the same vectors in another order.
    remote = pd.DataFrame({"product_id": ["c", "a", "b"], "embedding": list(local[[2, 0, 1]])})

    same = compare(local_ids, local, remote)

    assert same["parity"] is True
    assert (same["compared"], same["identical_rows"]) == (3, 3)
    assert same["max_abs_difference"] == 0.0

    changed = remote.copy()
    changed.at[0, "embedding"] = np.array([0.8, 0.6], dtype=np.float32)
    assert compare(local_ids, local, changed)["parity"] is False
    # A product missing on one side is not parity either.
    assert compare(local_ids, local, remote.iloc[:2])["parity"] is False
