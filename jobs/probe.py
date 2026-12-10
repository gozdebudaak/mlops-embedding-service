"""Runs on Databricks serverless compute and reports what it finds there.

The image of the service is built by us, so we know what is in it. Serverless
compute is somebody else's machine with somebody else's Python environment:
before the embedding job is moved there, this script measures what the job
would get. It uses the standard library only, so it needs nothing installed.

Arguments: a path in a volume to write the result to, and a table to read.
Sent and run with: make dbx-probe
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse

MARKER = "PROBE_RESULT "

# What the embedding job and the classifier need, and what talks to Databricks.
PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "torch",
    "sentence-transformers",
    "transformers",
    "scikit-learn",
    "huggingface-hub",
    "mlflow",
    "mlflow-skinny",
    "databricks-connect",
    "databricks-sdk",
    "pyyaml",
)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# Where a job would have to go: packages, the embedding model, the dataset.
URLS = {
    "pypi.org": "https://pypi.org/simple/pip/",
    "files.pythonhosted.org": "https://files.pythonhosted.org/",
    "download.pytorch.org": "https://download.pytorch.org/whl/cpu/",
    "huggingface.co (api)": f"https://huggingface.co/api/models/{MODEL}",
    "huggingface.co (model file)": f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model.safetensors",
    "github.com": "https://github.com/",
    "example.com": "https://example.com/",
}


def reach(url: str) -> dict:
    """Ask for the first bytes of a URL; say what answered, or why nothing did."""
    request = urllib.request.Request(url, headers={"User-Agent": "probe", "Range": "bytes=0-99"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            answer = {
                "ok": True,
                "status": response.status,
                "host": urlparse(response.url).hostname,
            }
    except urllib.error.HTTPError as error:
        # The host answered, with a refusal: the network path exists.
        answer = {"ok": True, "status": error.code, "host": urlparse(error.url).hostname}
    except Exception as error:  # noqa: BLE001 - every failure is a finding here
        answer = {"ok": False, "error": f"{type(error).__name__}: {error}"[:160]}
    answer["ms"] = round((time.perf_counter() - started) * 1000)
    return answer


def first_line(path: str) -> str | None:
    try:
        return Path(path).read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def machine() -> dict:
    meminfo = first_line("/proc/meminfo") or ""
    kilobytes = int(meminfo.split()[1]) if meminfo.startswith("MemTotal") else 0
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "cpus": os.cpu_count(),
        "cpus_usable": usable,
        "memory_gb": round(kilobytes / 1024 / 1024, 1),
        # Limits of the container, if it has any ("max" means none).
        "cgroup_memory_max": first_line("/sys/fs/cgroup/memory.max"),
        "cgroup_cpu_max": first_line("/sys/fs/cgroup/cpu.max"),
        "tmp_free_gb": round(shutil.disk_usage("/tmp").free / 1024**3, 1),
        "runtime": os.environ.get("DATABRICKS_RUNTIME_VERSION"),
        # Only the host of the package index: such a URL can carry a token.
        "pip_index_host": urlparse(os.environ.get("PIP_INDEX_URL", "")).hostname,
        "proxy_set": any(os.environ.get(name) for name in ("HTTPS_PROXY", "https_proxy")),
    }


def packages() -> dict:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def spark_read(table: str) -> dict:
    """Read the product table the way the job would: through Spark, into pandas."""
    try:
        from pyspark.sql import SparkSession

        spark = SparkSession.builder.getOrCreate()
        started = time.perf_counter()
        frame = spark.table(table).toPandas()
        seconds = round(time.perf_counter() - started, 1)
        return {"ok": True, "version": spark.version, "rows": len(frame), "seconds": seconds}
    except Exception as error:  # noqa: BLE001 - every failure is a finding here
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}


def main() -> None:
    result_path = sys.argv[1] if len(sys.argv) > 1 else None
    table = sys.argv[2] if len(sys.argv) > 2 else None
    result = {
        "machine": machine(),
        "packages": packages(),
        "network": {name: reach(url) for name, url in URLS.items()},
        "spark": spark_read(table) if table else None,
    }
    text = json.dumps(result, sort_keys=True)
    # Two ways out: the log of the run, and a file in the volume.
    print(MARKER + text)
    if result_path:
        Path(result_path).parent.mkdir(parents=True, exist_ok=True)
        Path(result_path).write_text(text)


if __name__ == "__main__":
    main()
