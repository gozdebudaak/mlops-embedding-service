"""Parity check: are the vectors made on Databricks the vectors made on the laptop?

Same model commit and same text template, but another machine and other
library versions. This downloads the vectors the embedding job landed in the
volume and compares them, product by product, with artifacts/catalog/ from
the batch job on the laptop. Exits with status 1 when they differ.

Run with: uv run python -m embedding_service.pipeline.compare_embeddings
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

from embedding_service.config import (
    CATALOG_EMBEDDINGS,
    CATALOG_MANIFEST,
    CATALOG_PRODUCTS,
    load_params,
)
from embedding_service.lakehouse import Lakehouse
from embedding_service.lineage import read_json
from embedding_service.parity import MIN_COSINE, cosine_per_row, has_parity
from embedding_service.tables import LANDED_PROPERTY, full_name


def compare(local_ids: pd.Series, local: np.ndarray, remote: pd.DataFrame) -> dict[str, Any]:
    """Line the two sides up by product_id and measure how far apart they are."""
    remote = remote.set_index("product_id")
    shared = [product_id for product_id in local_ids if product_id in remote.index]
    positions = pd.Series(range(len(local_ids)), index=local_ids)
    left = local[positions[shared].to_numpy()]
    right = np.stack(remote.loc[shared, "embedding"].to_numpy()).astype(np.float32)
    cosines = cosine_per_row(left, right)
    difference = np.abs(left - right)
    return {
        "local_rows": len(local_ids),
        "remote_rows": len(remote),
        "compared": len(shared),
        "identical_rows": int(np.sum(np.all(left == right, axis=1))),
        "max_abs_difference": float(difference.max()),
        "min_cosine": float(cosines.min()),
        "mean_cosine": float(cosines.mean()),
        "parity": has_parity(cosines) and len(shared) == len(local_ids) == len(remote),
    }


def main() -> None:
    names = load_params().databricks
    table = full_name(names.catalog, names.schema, names.embeddings_table)
    lake = Lakehouse()
    table_properties = lake.table_properties(table)
    content = lake.read_file(table_properties[LANDED_PROPERTY])
    if content is None:
        raise SystemExit(f"The file {table} was made from is no longer in the volume.")
    remote = pd.read_parquet(io.BytesIO(content))

    manifest = read_json(CATALOG_MANIFEST)
    local_ids = pd.read_parquet(CATALOG_PRODUCTS)["product_id"]
    result = compare(local_ids, np.load(CATALOG_EMBEDDINGS), remote)

    # What each side says it was built with: explains a difference, does not decide it.
    def side(name: str, model: str, template: str, data: str, libraries: dict[str, str]) -> str:
        versions = ", ".join(f"{key} {value}" for key, value in sorted(libraries.items()))
        return f"{name}: model {model[:12]}, text template {template}, data {data[:12]}; {versions}"

    shown = ("numpy", "torch", "sentence-transformers")
    print(
        side(
            "Laptop    ",
            manifest["embedding_model"]["revision"],
            manifest["text_template_version"],
            manifest["data"]["content_sha256"],
            {name: manifest["libraries"][name] for name in shown},
        )
    )
    print(
        side(
            "Databricks",
            table_properties["embedding_service.model_revision"],
            table_properties["embedding_service.text_template_version"],
            table_properties["embedding_service.source_content_sha256"],
            {name: table_properties[f"embedding_service.library.{name}"] for name in shown},
        )
    )
    print(
        f"Compared {result['compared']} products "
        f"(laptop {result['local_rows']}, Databricks {result['remote_rows']}): "
        f"min cosine {result['min_cosine']:.6f}, mean {result['mean_cosine']:.6f} "
        f"(required {MIN_COSINE})"
    )
    print(
        f"Largest difference in one number: {result['max_abs_difference']:.2e}; "
        f"{result['identical_rows']} vectors are identical bit for bit."
    )
    if not result["parity"]:
        raise SystemExit("No parity: the two sides do not hold the same vectors.")
    print("Parity: the vectors made on Databricks match the ones made on the laptop.")


if __name__ == "__main__":
    main()
