"""Runs on Databricks serverless compute: the training step, as one task.

Only the entry point. The work is in embedding_service/classifier_model.py,
which is copied to the workspace with the rest of the source; this file puts
that copy on the import path, gets the Spark session and hands over.

Arguments:
  --root         the folder the project was copied to
  --result       a path in a volume to write the result to
  --experiment   the workspace path of the MLflow experiment
  --git-commit   the commit of the code that was copied
  --git-dirty    whether that code had uncommitted changes
                 (the compute has no repository to ask)
  --schema       the schema to work in, if not the one of params.yaml
Sent and run with: make dbx-train, or as a task of the job in databricks.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

MARKER = "TRAIN_RESULT "


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--git-commit", default="unknown")
    parser.add_argument("--git-dirty", default="unknown")
    parser.add_argument("--schema", default="")
    args = parser.parse_args()
    sys.path.insert(0, f"{args.root}/src")

    from pyspark.sql import SparkSession

    from embedding_service.classifier_model import train_classifier
    from embedding_service.config import load_params

    params = load_params(f"{args.root}/params.yaml", schema=args.schema or None)
    spark = SparkSession.builder.getOrCreate()
    # An experiment is an object in a workspace folder; files there are under
    # /Workspace, objects are named without it.
    result = train_classifier(
        spark,
        params,
        args.experiment.removeprefix("/Workspace"),
        {"commit": args.git_commit, "dirty": args.git_dirty},
    )

    result["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    text = json.dumps(result, sort_keys=True)
    # Two ways out: the log of the run, and a file in the volume.
    print(MARKER + text)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result).write_text(text)


if __name__ == "__main__":
    main()
