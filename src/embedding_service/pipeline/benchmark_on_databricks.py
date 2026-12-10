"""Measure on serverless compute how fast the machine embeds, and compare.

Sends jobs/benchmark_embedding.py as one run, with the environment of the
embedding job. The run reads the first products of the product table and
writes to no table. The result is kept in artifacts/databricks/benchmark.json
and put next to the laptop's (from "make benchmark") when that exists.

Run with: uv run python -m embedding_service.pipeline.benchmark_on_databricks
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from databricks.sdk.errors import DatabricksError

from embedding_service.benchmark import (
    DATABRICKS_RESULT,
    LAPTOP_RESULT,
    PRODUCTS,
    compare,
    describe,
)
from embedding_service.config import DatabricksParams, load_params
from embedding_service.lakehouse import Lakehouse, RemoteRun, marked_json
from embedding_service.pipeline.embed_on_databricks import job_dependencies, project_files

JOB_FILE = Path("jobs") / "benchmark_embedding.py"
MARKER = "BENCHMARK_RESULT "


def run_benchmark(
    lake: Lakehouse, params: DatabricksParams
) -> tuple[RemoteRun, dict[str, Any] | None]:
    landed = f"/Volumes/{params.catalog}/{params.schema}/{params.volume}/runs/benchmark.json"
    run = lake.run_python_file(
        JOB_FILE,
        parameters=[
            *("--root", "{root}", "--result", landed),
            *("--schema", params.schema, "--products", str(PRODUCTS)),
        ],
        environment_version=params.environment_version,
        # The libraries of the embedding job: the same code is measured.
        dependencies=job_dependencies(),
        ship=project_files(),
        on_start=lambda url: print(f"Started: {url}\nWaiting for the run to end ..."),
    )
    result = marked_json(run.logs, MARKER)
    if result is None and run.state == "SUCCESS" and (content := lake.read_file(landed)):
        result = json.loads(content)
    return run, result


def main() -> None:
    try:
        run, result = run_benchmark(Lakehouse(), load_params().databricks)
    except DatabricksError as error:
        raise SystemExit(f"The workspace refused: {error}") from error
    if result is None:
        raise SystemExit(f"The run ended as {run.state} without a result.\n{run.error or run.logs}")
    DATABRICKS_RESULT.parent.mkdir(parents=True, exist_ok=True)
    DATABRICKS_RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"{run.summary()}\n{describe(result)}")
    print(f"\nKept in {DATABRICKS_RESULT}")
    if LAPTOP_RESULT.exists():
        print("\n" + compare(json.loads(LAPTOP_RESULT.read_text()), result))
    else:
        print('\nNo laptop result to compare with: run "make benchmark".')


if __name__ == "__main__":
    main()
