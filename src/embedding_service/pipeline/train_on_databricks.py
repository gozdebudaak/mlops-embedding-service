"""Step 3 on Databricks: send the training step to serverless compute and wait.

Copies the source of this package and params.yaml to the workspace, runs
jobs/train_classifier.py once on serverless compute and prints what it did.
The run is tracked by the MLflow of the workspace and the model is registered
in Unity Catalog. The result is also kept in artifacts/databricks/train.json.

Run with: uv run python -m embedding_service.pipeline.train_on_databricks
"""

from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path
from typing import Any

from databricks.sdk.errors import DatabricksError

from embedding_service.config import Params, load_params
from embedding_service.lakehouse import Lakehouse, RemoteRun, marked_json
from embedding_service.lineage import git_state
from embedding_service.pipeline.embed_on_databricks import project_files

JOB_FILE = Path("jobs") / "train_classifier.py"
RESULT_FILE = Path("artifacts") / "databricks" / "train.json"
MARKER = "TRAIN_RESULT "


def job_dependencies() -> list[str]:
    """The one library that decides the model, at the version of the lock file.

    The environment has scikit-learn, but an older one. A model is a pickle of
    scikit-learn objects: the service loads it with the version of the lock
    file, so it is trained with that version. MLflow stays as the platform has
    it: its client is the platform's way to its own tracking server.
    """
    return [f"scikit-learn=={metadata.version('scikit-learn')}"]


def describe(result: dict[str, Any]) -> str:
    """What the training task did, from the result it left."""
    if result["skipped"]:
        return (
            f"{result['model']} version {result['version']} was trained from this input "
            f"({result['training_key'][:12]}): nothing trained, no new version."
        )
    metrics, seconds, machine = result["metrics"], result["seconds"], result["machine"]
    pools = ", ".join(f"{pool['library']} {pool['threads']}" for pool in machine["thread_pools"])
    libraries = ", ".join(f"{name} {version}" for name, version in result["libraries"].items())
    lines = [
        f"{result['model']} version {result['version']}, alias '{result['alias']}', "
        f"input {result['training_key'][:12]}.",
        f"Trained on version {result['embeddings_version']} of the embeddings table and "
        f"version {result['products_version']} of the product table.",
        f"accuracy {metrics['accuracy']:.6f}, macro F1 {metrics['macro_f1']:.6f} "
        f"({metrics['classes']:.0f} classes, {metrics['train_rows']:.0f} train rows, "
        f"{metrics['test_rows']:.0f} test rows, {metrics['excluded_rare_rows']:.0f} rare rows "
        f"left out)",
        f"Time: read {seconds['read']}s, train {seconds['train']}s, "
        f"register {seconds['register']}s",
        f"Libraries: {libraries}",
        f"Machine: {machine['cpus']} CPUs; thread pools: {pools or 'none'}",
        f"Tables as inputs of the run: {result['table_lineage']}",
        f"MLflow run {result['run_id']} in experiment {result['experiment']}",
    ]
    return "\n".join(lines)


def report(run: RemoteRun, result: dict[str, Any]) -> str:
    return f"{run.summary()}\n{describe(result)}"


def train(lake: Lakehouse, all_params: Params) -> tuple[RemoteRun, dict[str, Any] | None]:
    params = all_params.databricks
    landed = f"/Volumes/{params.catalog}/{params.schema}/{params.volume}/runs/train.json"
    git = git_state()
    # The experiment lives in the folder the project is copied to.
    experiment = "{root}/" + all_params.mlflow.experiment_name
    run = lake.run_python_file(
        JOB_FILE,
        parameters=[
            *("--root", "{root}", "--result", landed, "--experiment", experiment),
            *("--git-commit", git["commit"], "--git-dirty", git["dirty"]),
            *("--schema", params.schema),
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
    params = load_params()
    print("Installed before the job starts:", ", ".join(job_dependencies()))
    try:
        run, result = train(Lakehouse(), params)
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
