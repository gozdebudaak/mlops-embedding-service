"""Step 1 on Databricks: the product table as a Delta table in Unity Catalog.

Uploads data/products.parquet to a volume and replaces the table with its
content. The table, its comment and the content hash are written in one
commit, so a table version and the data it was made from cannot disagree.
Running it again with the same data changes nothing and adds no version.

Run with: uv run python -m embedding_service.pipeline.products_table
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from embedding_service.config import (
    PRODUCTS_FILE,
    PRODUCTS_MANIFEST,
    DatabricksParams,
    load_params,
)
from embedding_service.lakehouse import Lakehouse
from embedding_service.lineage import read_json
from embedding_service.tables import (
    CONTENT_PROPERTY,
    REVISION_PROPERTY,
    checked_name,
    checked_value,
    full_name,
)


def table_name(params: DatabricksParams) -> str:
    return full_name(params.catalog, params.schema, params.products_table)


def row_count(lake: Lakehouse, table: str) -> int:
    return int(lake.sql(f"SELECT count(*) FROM {table}").rows[0][0])


def load_products(
    lake: Lakehouse, params: DatabricksParams, manifest: dict[str, Any], file: Path
) -> str:
    """Make the table hold the content of the file; return what happened."""
    table = table_name(params)
    content = checked_value(manifest["content_sha256"])
    revision = checked_value(manifest["source"]["revision"])

    lake.ensure_schema(params.catalog, params.schema, "Product similarity: data and models")
    lake.ensure_volume(
        params.catalog, params.schema, params.volume, "Files as they arrive, before they are tables"
    )

    # Same hash and same number of rows: the table already is this file.
    if lake.table_exists(table) and lake.table_property(table, CONTENT_PROPERTY) == content:
        if row_count(lake, table) == manifest["rows"]:
            return f"{table} already holds this content ({content[:12]}): no new version."

    # The hash is part of the path, so a file is never overwritten by another.
    landed = "/".join(
        ("/Volumes", params.catalog, params.schema, params.volume, "products", content[:12])
    )
    landed = checked_value(f"{landed}/{file.name}")
    lake.upload(file, landed)

    columns = ", ".join(checked_name(column) for column in manifest["columns"])
    lake.sql(
        f"CREATE OR REPLACE TABLE {table} "
        f"COMMENT 'Products to embed, one row per product' "
        f"TBLPROPERTIES ('{CONTENT_PROPERTY}' = '{content}', '{REVISION_PROPERTY}' = '{revision}') "
        f"AS SELECT {columns} FROM read_files('{landed}', format => 'parquet')"
    )

    rows = row_count(lake, table)
    if rows != manifest["rows"]:
        raise RuntimeError(f"{table} has {rows} rows, the manifest says {manifest['rows']}.")
    version = lake.sql(f"DESCRIBE HISTORY {table} LIMIT 1").rows[0][0]
    return f"{table} is at version {version}: {rows} rows, content {content[:12]}."


def main() -> None:
    params = load_params().databricks
    if not PRODUCTS_FILE.exists():
        raise SystemExit(f'No {PRODUCTS_FILE}: run "make data" first.')
    try:
        print(load_products(Lakehouse(), params, read_json(PRODUCTS_MANIFEST), PRODUCTS_FILE))
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
