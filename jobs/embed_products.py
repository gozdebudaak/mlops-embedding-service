"""Runs on Databricks serverless compute: the embedding job, as one task.

Only the entry point. The work is in embedding_service/embedding_table.py,
which is copied to the workspace with the rest of the source; this file puts
that copy on the import path, gets the Spark session and hands over.

Arguments:
  --root           the folder the project was copied to
  --result         a path in a volume to write the result to
  --schema         the schema to work in, if not the one of params.yaml
  --max-products   embed only the first so many products (0: all)
  --verify         compare a sample with the stored vectors even when the
                   libraries are the ones that made them
Sent and run with: make dbx-embed, or as a task of the job in databricks.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

MARKER = "EMBED_RESULT "


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--schema", default="")
    parser.add_argument("--max-products", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, f"{args.root}/src")

    from pyspark.sql import SparkSession

    from embedding_service.config import load_params
    from embedding_service.embedding_table import embed_products

    params = load_params(f"{args.root}/params.yaml", schema=args.schema or None)
    spark = SparkSession.builder.getOrCreate()
    result = embed_products(spark, params, max_products=args.max_products, verify=args.verify)

    result["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    text = json.dumps(result, sort_keys=True)
    # Two ways out: the log of the run, and a file in the volume.
    print(MARKER + text)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result).write_text(text)


if __name__ == "__main__":
    main()
