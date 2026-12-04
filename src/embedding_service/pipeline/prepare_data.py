"""Step 1: download the pinned dataset and write the product table.

Output: data/products.parquet and data/products.manifest.json. The manifest
records which source file and which rows the rest of the pipeline uses.

Run with: uv run python -m embedding_service.pipeline.prepare_data
"""

from __future__ import annotations

import pandas as pd
from huggingface_hub import hf_hub_download

from embedding_service.config import (
    DATA_DIR,
    PRODUCTS_FILE,
    PRODUCTS_MANIFEST,
    DataParams,
    load_params,
)
from embedding_service.lineage import content_sha256, file_sha256, write_json

# Source column -> name used in this project.
SOURCE_COLUMNS = {
    "product_code": "product_id",
    "prod_name": "name",
    "detail_desc": "description",
    "product_type_name": "product_type",
    "product_group_name": "product_group",
    "index_group_name": "department",
}


def select_products(raw: pd.DataFrame, max_products: int, seed: int) -> pd.DataFrame:
    """Clean the source table and pick the products to embed.

    The source has one row per colour variant; variants share name and
    description, so only one row per product is kept. The result is sorted
    by product_id, which makes it independent of the source row order.
    """
    products = raw.rename(columns=SOURCE_COLUMNS)[list(SOURCE_COLUMNS.values())].copy()
    products["product_id"] = products["product_id"].astype(str)
    for column in ("name", "description"):
        products[column] = products[column].astype("string").str.strip()
    products = products.dropna(subset=["name", "description"])
    products = products[(products["name"] != "") & (products["description"] != "")]
    products = products.drop_duplicates(subset="product_id", keep="first")
    products = products.sort_values("product_id")
    if max_products and len(products) > max_products:
        products = products.sample(n=max_products, random_state=seed).sort_values("product_id")
    return products.reset_index(drop=True)


def download_source(params: DataParams) -> str:
    """Fetch the pinned source file; cached locally after the first call."""
    return hf_hub_download(
        params.source_repo,
        params.source_file,
        repo_type="dataset",
        revision=params.source_revision,
    )


def main() -> None:
    params = load_params().data
    source_path = download_source(params)
    raw = pd.read_parquet(source_path, columns=list(SOURCE_COLUMNS))
    products = select_products(raw, params.max_products, params.seed)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    products.to_parquet(PRODUCTS_FILE, index=False)
    manifest = {
        "source": {
            "repo": params.source_repo,
            "revision": params.source_revision,
            "file": params.source_file,
            "sha256": file_sha256(source_path),
        },
        "source_rows": len(raw),
        "rows": len(products),
        "columns": list(products.columns),
        "max_products": params.max_products,
        "seed": params.seed,
        "content_sha256": content_sha256(products),
    }
    write_json(PRODUCTS_MANIFEST, manifest)
    print(f"Wrote {len(products)} products to {PRODUCTS_FILE}")
    print(f"Content hash: {manifest['content_sha256']}")


if __name__ == "__main__":
    main()
