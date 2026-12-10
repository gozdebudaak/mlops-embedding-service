"""Step 2 on Databricks: one vector per product, as a Delta table.

This module runs on serverless compute (started by jobs/embed_products.py).
It reads the product table at one version, makes the vectors with the same
Embedder and the same text template as the batch job on the laptop and the
inference service, and writes them next to the products in Unity Catalog.

The table says what it was made from: the version and content hash of the
product table, the model commit, the text template and the library versions.
The first three are hashed into one key; a run that finds the same key on the
table does nothing, because the same input gives the same vectors.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embedding_service.config import EmbeddingParams, Params
from embedding_service.parity import cosine_per_row, has_parity
from embedding_service.tables import (
    CONTENT_PROPERTY,
    INPUT_PROPERTY,
    LANDED_PROPERTY,
    checked_value,
    full_name,
)
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text

# The libraries the vectors depend on; recorded on the table, not part of the key.
LIBRARIES = ("torch", "sentence-transformers", "transformers", "numpy")


# Set when vectors made with other libraries were found to match the stored ones.
VERIFIED_PROPERTY = "embedding_service.verified_with"
VERIFY_PRODUCTS = 200


def library_versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in LIBRARIES}


def library_label(libraries: dict[str, str]) -> str:
    """The libraries as one value of a table property: name:version/name:version."""
    return "/".join(f"{name}:{libraries[name]}" for name in sorted(libraries))


def made_with(table_properties: dict[str, str]) -> dict[str, str]:
    """The libraries the vectors of a table were made with, as the table records them."""
    return {
        name: table_properties.get(f"embedding_service.library.{name}", "unknown")
        for name in LIBRARIES
    }


def input_key(
    content_sha256: str, embedding: EmbeddingParams, template_version: str, max_products: int = 0
) -> str:
    """One hash for everything that decides the vectors: data, model, text template.

    A sample is other output than the whole table, so its size is part of the
    key; the key of the whole table is the same as before samples existed.
    """
    parts: dict[str, Any] = {
        "content_sha256": content_sha256,
        "model_name": embedding.model_name,
        "model_revision": embedding.model_revision,
        "normalize": embedding.normalize,
        "text_template_version": template_version,
    }
    if max_products:
        parts["max_products"] = max_products
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def properties(spark: Any, table: str) -> dict[str, str]:
    rows = spark.sql(f"SHOW TBLPROPERTIES {table}").collect()
    return {row["key"]: row["value"] for row in rows}


def latest_version(spark: Any, table: str) -> int:
    return int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").collect()[0]["version"])


def row_count(spark: Any, table: str) -> int:
    return int(spark.sql(f"SELECT count(*) AS n FROM {table}").collect()[0]["n"])


def create_statement(table: str, landed: str, table_properties: dict[str, str]) -> str:
    """Replace the table with the content of the landed file, in one commit."""
    listed = ", ".join(
        f"'{checked_value(key)}' = '{checked_value(value)}'"
        for key, value in sorted(table_properties.items())
    )
    return (
        f"CREATE OR REPLACE TABLE {table} "
        f"COMMENT 'One embedding vector per product' "
        f"TBLPROPERTIES ({listed}) "
        f"AS SELECT product_id, embedding FROM read_files('{checked_value(landed)}', "
        f"format => 'parquet')"
    )


def default_embedder(params: EmbeddingParams) -> Any:
    # Imported here: torch is installed for the run, and tests do not need it.
    from embedding_service.embedder import Embedder

    return Embedder.load(params)


def product_texts(products: pd.DataFrame) -> list[str]:
    """The text that is embedded for each product, in the order of the frame."""
    # A NULL in the table arrives as None or as NaN, depending on the pandas
    # version of the environment; the text template knows only None.
    return [
        build_text(None if pd.isna(name) else name, None if pd.isna(description) else description)
        for name, description in zip(products["name"], products["description"], strict=True)
    ]


def verify_vectors(
    spark: Any, source: str, source_version: int, target: str, embedder: Any, count: int
) -> dict[str, Any]:
    """Embed the first products again and compare with the vectors the table holds.

    The libraries are not part of the input key: an upgrade must not embed
    everything again when the vectors stay the same. This is what makes that
    safe: it measures whether they stayed the same.
    """
    products = spark.sql(
        f"SELECT product_id, name, description FROM {source} "
        f"VERSION AS OF {source_version} ORDER BY product_id LIMIT {int(count)}"
    ).toPandas()
    stored = spark.sql(
        f"SELECT product_id, embedding FROM {target} ORDER BY product_id LIMIT {int(count)}"
    ).toPandas()
    if list(products["product_id"]) != list(stored["product_id"]):
        raise RuntimeError(f"{target} and {source} do not start with the same products.")
    fresh = np.asarray(embedder.encode(product_texts(products)), dtype=np.float32)
    kept = np.stack(stored["embedding"].to_numpy()).astype(np.float32)
    cosines = cosine_per_row(fresh, kept)
    return {
        "compared": len(products),
        "identical_rows": int(np.sum(np.all(fresh == kept, axis=1))),
        "max_abs_difference": float(np.abs(fresh - kept).max()),
        "min_cosine": round(float(cosines.min()), 6),
        "parity": has_parity(cosines),
    }


def embed_products(
    spark: Any,
    params: Params,
    load_embedder: Callable[[EmbeddingParams], Any] = default_embedder,
    volumes: Path = Path("/Volumes"),
    max_products: int = 0,
    verify: bool = False,
) -> dict[str, Any]:
    """Make the embeddings table match the product table; return what happened.

    max_products embeds only the first so many products (by product_id): a
    development target runs the whole pipeline on a sample. 0 means all.

    When the vectors are already there but this environment has other
    libraries than the ones that made them, a sample is embedded again and
    compared: the run fails if the vectors differ. verify asks for that
    comparison also when the libraries are the same.
    """
    names = params.databricks
    source = full_name(names.catalog, names.schema, names.products_table)
    target = full_name(names.catalog, names.schema, names.embeddings_table)

    source_version = latest_version(spark, source)
    content = properties(spark, source).get(CONTENT_PROPERTY)
    if not content:
        raise RuntimeError(f'{source} has no content hash: load it with "make dbx-products".')
    key = input_key(content, params.embedding, TEXT_TEMPLATE_VERSION, max_products)

    # Same data, same model, same text template: the vectors are already there.
    kept = properties(spark, target) if spark.catalog.tableExists(target) else {}
    if kept.get(INPUT_PROPERTY) == key:
        expected = row_count(spark, source)
        rows = row_count(spark, target)
        if rows == (min(expected, max_products) if max_products else expected):
            result = {
                "skipped": True,
                "table": target,
                "version": latest_version(spark, target),
                "input_key": key,
            }
            now = library_versions()
            known = library_label(now) in {
                library_label(made_with(kept)),
                kept.get(VERIFIED_PROPERTY),
            }
            if verify or not known:
                check = verify_vectors(
                    spark,
                    source,
                    source_version,
                    target,
                    load_embedder(params.embedding),
                    # A sample smaller than that is compared whole.
                    min(VERIFY_PRODUCTS, rows),
                )
                check |= {
                    "reason": "asked for; the libraries are the ones known to make these vectors"
                    if known
                    else "other libraries than the ones the vectors were made with",
                    "made_with": made_with(kept),
                    "now": now,
                }
                if not check["parity"]:
                    raise RuntimeError(
                        f"The vectors in {target} are not the vectors this environment makes: "
                        f"lowest cosine {check['min_cosine']} over {check['compared']} products. "
                        f"Made with {library_label(check['made_with'])}, "
                        f"now {library_label(now)}. Nothing was changed."
                    )
                if not known:
                    # Remember the answer: the next run does not load the model to ask again.
                    label = checked_value(library_label(now))
                    spark.sql(
                        f"ALTER TABLE {target} "
                        f"SET TBLPROPERTIES ('{VERIFIED_PROPERTY}' = '{label}')"
                    )
                    result["version"] = latest_version(spark, target)
                result["verified"] = check
            return result

    # Read one version of the table: a change during the run cannot mix in.
    started = time.perf_counter()
    products = spark.sql(
        f"SELECT product_id, name, description FROM {source} "
        f"VERSION AS OF {source_version} ORDER BY product_id"
        + (f" LIMIT {int(max_products)}" if max_products else "")
    ).toPandas()
    read_seconds = time.perf_counter() - started
    # A run that starts in the middle of a load (rows deleted, not yet
    # written again) must not replace the vectors with nothing.
    if products.empty:
        raise RuntimeError(
            f"{source} has no products at version {source_version}: nothing embedded, "
            "the vectors stay as they are."
        )
    texts = product_texts(products)

    started = time.perf_counter()
    embedder = load_embedder(params.embedding)
    load_seconds = time.perf_counter() - started

    started = time.perf_counter()
    embeddings = embedder.encode(texts)
    embed_seconds = time.perf_counter() - started

    # Land the vectors as a file first, then make the table from the file:
    # the same two steps as for the products.
    started = time.perf_counter()
    folder = volumes / names.catalog / names.schema / names.volume / "product_embeddings" / key[:12]
    folder.mkdir(parents=True, exist_ok=True)
    landed = folder / "embeddings.parquet"
    frame = pd.DataFrame({"product_id": products["product_id"], "embedding": list(embeddings)})
    frame.to_parquet(landed, index=False)

    libraries = library_versions()
    table_properties = {
        INPUT_PROPERTY: key,
        LANDED_PROPERTY: landed.as_posix(),
        "embedding_service.source_table": source,
        "embedding_service.source_version": str(source_version),
        "embedding_service.source_content_sha256": content,
        "embedding_service.model_name": params.embedding.model_name,
        "embedding_service.model_revision": params.embedding.model_revision,
        "embedding_service.text_template_version": TEXT_TEMPLATE_VERSION,
        "embedding_service.dimension": str(embeddings.shape[1]),
        "embedding_service.max_products": str(max_products),
        **{f"embedding_service.library.{name}": version for name, version in libraries.items()},
    }
    spark.sql(create_statement(target, landed.as_posix(), table_properties))
    rows = row_count(spark, target)
    if rows != len(products):
        raise RuntimeError(f"{target} has {rows} rows, {len(products)} products were embedded.")
    write_seconds = time.perf_counter() - started

    return {
        "skipped": False,
        "table": target,
        "version": latest_version(spark, target),
        "input_key": key,
        "rows": rows,
        "dimension": int(embeddings.shape[1]),
        "source_version": source_version,
        "landed_file": landed.as_posix(),
        "libraries": libraries,
        "seconds": {
            "read": round(read_seconds, 1),
            "load_model": round(load_seconds, 1),
            "embed": round(embed_seconds, 1),
            "write": round(write_seconds, 1),
        },
        "products_per_second": round(rows / embed_seconds),
    }
