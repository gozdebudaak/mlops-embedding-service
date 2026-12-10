"""Step 2 on Databricks: send the embedding job to serverless compute and wait.

Copies the source of this package and params.yaml to the workspace, runs
jobs/embed_products.py once on serverless compute and prints what it did.
The result is also kept in artifacts/databricks/embed.json.

Run with: uv run python -m embedding_service.pipeline.embed_on_databricks
"""

from __future__ import annotations

import argparse
import json
from importlib import metadata
from pathlib import Path
from typing import Any

from databricks.sdk.errors import DatabricksError

from embedding_service.config import DEFAULT_PARAMS_PATH, DatabricksParams, load_params
from embedding_service.lakehouse import Lakehouse, RemoteRun, marked_json

JOB_FILE = Path("jobs") / "embed_products.py"
SOURCE_DIR = Path("src") / "embedding_service"
RESULT_FILE = Path("artifacts") / "databricks" / "embed.json"
MARKER = "EMBED_RESULT "

# The CPU-only builds of torch. The build on PyPI brings the GPU libraries.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def job_dependencies() -> list[str]:
    """What the serverless environment lacks, as lines of a requirements.txt.

    Only the libraries that are missing there, at the versions installed here
    (the lock file), so the vectors are made by the same model code as on the
    laptop and in the service. numpy, pandas and the rest stay as the
    environment has them: the platform's own libraries were tested with those.
    """

    def installed(name: str) -> str:
        return metadata.version(name).split("+")[0]

    return [
        f"--extra-index-url {TORCH_CPU_INDEX}",
        f"sentence-transformers=={installed('sentence-transformers')}",
        f"transformers=={installed('transformers')}",
        f"torch=={installed('torch')}+cpu",
    ]


def project_files() -> list[Path]:
    """The files the job needs in the workspace: the package source and the parameters."""
    return [DEFAULT_PARAMS_PATH, *sorted(SOURCE_DIR.rglob("*.py"))]


def describe(result: dict[str, Any]) -> str:
    """What the embedding task did, from the result it left."""
    if result["skipped"]:
        text = (
            f"{result['table']} already holds the vectors of this input "
            f"({result['input_key'][:12]}): version {result['version']}, nothing embedded."
        )
        if check := result.get("verified"):
            made = ", ".join(f"{name} {version}" for name, version in check["made_with"].items())
            now = ", ".join(f"{name} {version}" for name, version in check["now"].items())
            text += (
                f"\nChecked {check['compared']} products ({check['reason']}): "
                f"lowest cosine {check['min_cosine']:.6f}, "
                f"largest difference {check['max_abs_difference']:.2e}, "
                f"{check['identical_rows']} identical bit for bit."
                f"\nMade with: {made}\nNow:       {now}"
            )
        return text
    seconds = result["seconds"]
    libraries = ", ".join(f"{name} {version}" for name, version in result["libraries"].items())
    lines = [
        f"{result['table']} is at version {result['version']}: {result['rows']} rows, "
        f"{result['dimension']} dimensions, input {result['input_key'][:12]}.",
        f"Made from version {result['source_version']} of the product table.",
        f"Time: read {seconds['read']}s, load model {seconds['load_model']}s, "
        f"embed {seconds['embed']}s ({result['products_per_second']} products/s), "
        f"write {seconds['write']}s",
        f"Libraries: {libraries}",
    ]
    return "\n".join(lines)


def report(run: RemoteRun, result: dict[str, Any]) -> str:
    return f"{run.summary()}\n{describe(result)}"


def embed(
    lake: Lakehouse, params: DatabricksParams, verify: bool = False
) -> tuple[RemoteRun, dict[str, Any] | None]:
    landed = f"/Volumes/{params.catalog}/{params.schema}/{params.volume}/runs/embed.json"
    run = lake.run_python_file(
        JOB_FILE,
        parameters=[
            *("--root", "{root}", "--result", landed, "--schema", params.schema),
            *(["--verify"] if verify else []),
        ],
        environment_version=params.environment_version,
        dependencies=job_dependencies(),
        ship=project_files(),
        on_start=lambda url: print(f"Started: {url}\nWaiting for the run to end ..."),
    )
    result = marked_json(run.logs, MARKER)
    if result is None and run.state == "SUCCESS" and (content := lake.read_file(landed)):
        result = json.loads(content)
    return run, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify", action="store_true", help="Compare a sample with the stored vectors"
    )
    verify = parser.parse_args().verify
    params = load_params().databricks
    print("Installed before the job starts:", ", ".join(job_dependencies()[1:]))
    try:
        run, result = embed(Lakehouse(), params, verify)
    except DatabricksError as error:
        raise SystemExit(f"The workspace refused: {error}") from error
    if result is None:
        raise SystemExit(f"The run ended as {run.state} without a result.\n{run.error or run.logs}")
    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULT_FILE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(report(run, result))
    print(f"\nKept in {RESULT_FILE}")


if __name__ == "__main__":
    main()
