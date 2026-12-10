"""What the tasks of the pipeline job did in their last run.

"databricks bundle run" says whether the job succeeded. Each task also leaves
a JSON file in the volume; this reads the two files and prints them as the
single-task commands ("make dbx-embed", "make dbx-train") print theirs.
Each target of the bundle has a schema, and so a volume, of its own:
"make dbx-run" names the schema of the target it ran.

Run with: uv run python -m embedding_service.pipeline.pipeline_results --target dev
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from embedding_service.config import DatabricksParams, load_params
from embedding_service.lakehouse import Lakehouse
from embedding_service.pipeline import embed_on_databricks, train_on_databricks

# Task key in databricks.yml -> how to describe the result that task leaves.
TASKS: dict[str, Callable[[dict[str, Any]], str]] = {
    "embed": embed_on_databricks.describe,
    "train": train_on_databricks.describe,
}


BUNDLE_FILE = Path("databricks.yml")


def target_schema(target: str, bundle_file: Path = BUNDLE_FILE) -> str:
    """The schema a target of the bundle works in: databricks.yml decides."""
    targets = yaml.safe_load(bundle_file.read_text())["targets"]
    if target not in targets:
        raise SystemExit(f"{bundle_file} has no target {target!r}: it has {sorted(targets)}.")
    return targets[target]["variables"]["schema"]


def results_folder(params: DatabricksParams) -> str:
    return f"/Volumes/{params.catalog}/{params.schema}/{params.volume}/runs"


def results(lake: Lakehouse, params: DatabricksParams) -> str:
    lines = []
    for task, describe in TASKS.items():
        content = lake.read_file(f"{results_folder(params)}/{task}.json")
        result = json.loads(content) if content else None
        # The file stays when a later run fails: the time says which run wrote it.
        finished = (
            f" (finished {result.get('finished_at', 'at an unknown time')})" if result else ""
        )
        lines.append(f"Task {task}{finished}:")
        text = describe(result) if result else "no result in the volume"
        lines += [f"  {line}" for line in text.splitlines()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Target of the bundle that ran")
    target = parser.parse_args().target
    params = load_params(schema=target_schema(target)).databricks
    print(f"Target {target}, schema {params.catalog}.{params.schema}")
    print(results(Lakehouse(), params))


if __name__ == "__main__":
    main()
