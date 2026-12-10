"""Runs on Databricks serverless compute: how fast this machine embeds.

Only the entry point. The measurement is in embedding_service/benchmark.py,
the same function "make benchmark" runs on the laptop. Reads the first
products of the product table and writes to no table.

Arguments:
  --root       the folder the project was copied to
  --result     a path in a volume to write the result to
  --schema     the schema to read the products from, if not the one of params.yaml
  --products   how many products to embed
Sent and run with: make dbx-benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

MARKER = "BENCHMARK_RESULT "


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--schema", default="")
    parser.add_argument("--products", type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, f"{args.root}/src")

    from pyspark.sql import SparkSession

    from embedding_service.benchmark import benchmark
    from embedding_service.config import load_params
    from embedding_service.embedding_table import product_texts
    from embedding_service.tables import full_name

    params = load_params(f"{args.root}/params.yaml", schema=args.schema or None)
    names = params.databricks
    source = full_name(names.catalog, names.schema, names.products_table)
    spark = SparkSession.builder.getOrCreate()
    products = spark.sql(
        f"SELECT product_id, name, description FROM {source} "
        f"ORDER BY product_id LIMIT {int(args.products)}"
    ).toPandas()
    result = benchmark(product_texts(products), params.embedding)

    result["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    text = json.dumps(result, sort_keys=True)
    print(MARKER + text)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result).write_text(text)


if __name__ == "__main__":
    main()
