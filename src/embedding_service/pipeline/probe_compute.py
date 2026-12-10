"""Measure serverless compute before a job is moved there.

Sends jobs/probe.py to the workspace, runs it once on serverless compute and
prints what it found: the machine, the installed libraries, which hosts it can
reach, and whether it can read the product table. The result is also kept in
artifacts/databricks/probe.json.

Run with: uv run python -m embedding_service.pipeline.probe_compute
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from databricks.sdk.errors import DatabricksError

from embedding_service.config import DatabricksParams, load_params
from embedding_service.lakehouse import Lakehouse, RemoteRun, marked_json
from embedding_service.pipeline.products_table import table_name

PROBE_FILE = Path("jobs") / "probe.py"
RESULT_FILE = Path("artifacts") / "databricks" / "probe.json"
MARKER = "PROBE_RESULT "


def report(run: RemoteRun, result: dict[str, Any]) -> str:
    machine = result["machine"]
    lines = [
        run.summary(),
        "",
        f"Machine    Python {machine['python']} on {machine['system']}, "
        f"{machine['cpus_usable'] or machine['cpus']} CPUs, {machine['memory_gb']} GB memory, "
        f"{machine['tmp_free_gb']} GB free in /tmp",
        f"           container limits: memory {machine['cgroup_memory_max']}, "
        f"cpu {machine['cgroup_cpu_max']}",
        f"           package index: {machine['pip_index_host'] or 'not set (pypi.org)'}, "
        f"proxy: {'yes' if machine['proxy_set'] else 'no'}",
        "",
        "Libraries",
    ]
    lines += [
        f"  {name:<22} {version or 'not installed'}" for name, version in result["packages"].items()
    ]
    lines += ["", "Network"]
    for name, answer in result["network"].items():
        if answer["ok"]:
            detail = f"HTTP {answer['status']} from {answer['host']} in {answer['ms']} ms"
        else:
            detail = f"NOT REACHED: {answer['error']}"
        lines.append(f"  {name:<28} {detail}")
    spark = result.get("spark")
    if spark:
        lines += ["", "Product table"]
        if spark["ok"]:
            lines.append(
                f"  {spark['rows']} rows read through Spark {spark['version']} "
                f"into pandas in {spark['seconds']} s"
            )
        else:
            lines.append(f"  NOT READ: {spark['error']}")
    return "\n".join(lines)


def probe(lake: Lakehouse, params: DatabricksParams) -> tuple[RemoteRun, dict[str, Any] | None]:
    landed = f"/Volumes/{params.catalog}/{params.schema}/{params.volume}/probe/result.json"
    run = lake.run_python_file(
        PROBE_FILE,
        parameters=[landed, table_name(params)],
        environment_version=params.environment_version,
        on_start=lambda url: print(f"Started: {url}\nWaiting for the run to end ..."),
    )
    result = marked_json(run.logs, MARKER)
    if result is None and (content := lake.read_file(landed)):
        result = json.loads(content)
    return run, result


def main() -> None:
    params = load_params().databricks
    try:
        run, result = probe(Lakehouse(), params)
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
