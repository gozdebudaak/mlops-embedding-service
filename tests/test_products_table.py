from pathlib import Path

import pytest

from embedding_service.config import DatabricksParams
from embedding_service.lakehouse import Result, format_rows
from embedding_service.pipeline.products_table import load_products
from embedding_service.tables import CONTENT_PROPERTY, checked_name, checked_value

PARAMS = DatabricksParams(
    catalog="workspace",
    schema="embedding_service",
    volume="landing",
    products_table="products",
    embeddings_table="product_embeddings",
    model_name="product_category_classifier",
    environment_version="6",
)
TABLE = "workspace.embedding_service.products"
MANIFEST = {
    "content_sha256": "2a29a05c8a464c4d26826781be7cf93e4fd358bdfc8a0932642fbe3c62170533",
    "source": {"revision": "c75d224fb998b33fe2e4cd57d5e741b789be0a96"},
    "columns": ["product_id", "name"],
    "rows": 3,
}


class FakeLake:
    """A workspace in memory: one table with a version, properties and a row count."""

    def __init__(self, rows_after_load: int = 3) -> None:
        self.rows_after_load = rows_after_load
        self.created: list[str] = []
        self.uploads: list[str] = []
        self.statements: list[str] = []
        self.version: int | None = None
        self.properties: dict[str, str] = {}
        self.rows = 0

    def ensure_schema(self, catalog: str, schema: str, comment: str) -> bool:
        self.created.append(f"{catalog}.{schema}")
        return True

    def ensure_volume(self, catalog: str, schema: str, volume: str, comment: str) -> bool:
        self.created.append(f"{catalog}.{schema}.{volume}")
        return True

    def upload(self, file: Path, volume_path: str) -> None:
        self.uploads.append(volume_path)

    def table_exists(self, table: str) -> bool:
        return self.version is not None

    def table_property(self, table: str, key: str) -> str | None:
        return self.properties.get(key)

    def sql(self, statement: str) -> Result:
        self.statements.append(statement)
        if statement.startswith("CREATE OR REPLACE TABLE"):
            self.version = 0 if self.version is None else self.version + 1
            self.properties = {CONTENT_PROPERTY: MANIFEST["content_sha256"]}
            self.rows = self.rows_after_load
            return Result(columns=[], rows=[])
        if statement.startswith("SELECT count(*)"):
            return Result(columns=["count(1)"], rows=[[str(self.rows)]])
        if statement.startswith("DESCRIBE HISTORY"):
            return Result(columns=["version"], rows=[[str(self.version)]])
        raise AssertionError(f"Unexpected statement: {statement}")


def test_the_first_load_creates_the_table_with_its_content_hash(tmp_path):
    lake = FakeLake()

    message = load_products(lake, PARAMS, MANIFEST, tmp_path / "products.parquet")

    assert lake.created == ["workspace.embedding_service", "workspace.embedding_service.landing"]
    # The file lands under a folder named after its content.
    landed = "/Volumes/workspace/embedding_service/landing/products/2a29a05c8a46/products.parquet"
    assert lake.uploads == [landed]
    create = lake.statements[0]
    assert create.startswith(f"CREATE OR REPLACE TABLE {TABLE} ")
    assert f"'{CONTENT_PROPERTY}' = '{MANIFEST['content_sha256']}'" in create
    assert f"SELECT product_id, name FROM read_files('{landed}'" in create
    assert message == f"{TABLE} is at version 0: 3 rows, content 2a29a05c8a46."


def test_the_same_content_again_adds_no_version(tmp_path):
    lake = FakeLake()
    load_products(lake, PARAMS, MANIFEST, tmp_path / "products.parquet")

    message = load_products(lake, PARAMS, MANIFEST, tmp_path / "products.parquet")

    assert lake.version == 0
    assert len(lake.uploads) == 1
    assert message.endswith("no new version.")


def test_a_table_changed_behind_the_hash_is_loaded_again(tmp_path):
    # Somebody deleted rows with SQL: the hash still says "same content".
    lake = FakeLake()
    load_products(lake, PARAMS, MANIFEST, tmp_path / "products.parquet")
    lake.rows = 2

    load_products(lake, PARAMS, MANIFEST, tmp_path / "products.parquet")

    assert lake.version == 1
    assert lake.rows == 3


def test_a_load_with_the_wrong_number_of_rows_fails(tmp_path):
    lake = FakeLake(rows_after_load=2)

    with pytest.raises(RuntimeError, match="has 2 rows, the manifest says 3"):
        load_products(lake, PARAMS, MANIFEST, tmp_path / "products.parquet")


def test_names_and_values_that_could_change_the_statement_are_refused():
    assert checked_name("products") == "products"
    assert checked_value("/Volumes/a/b/c/products.parquet") == "/Volumes/a/b/c/products.parquet"
    for name in ("products; DROP TABLE x", "Products", "a.b", ""):
        with pytest.raises(ValueError):
            checked_name(name)
    for value in ("it's", "a b", "x') --", ""):
        with pytest.raises(ValueError):
            checked_value(value)


def test_rows_are_printed_as_aligned_text():
    result = Result(columns=["version", "operation"], rows=[["1", "DELETE"], ["0", None]])

    assert format_rows(result).splitlines() == [
        "version  operation",
        "1        DELETE",
        "0",
    ]
