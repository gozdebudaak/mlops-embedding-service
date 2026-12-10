import importlib.util
import json
from pathlib import Path

from embedding_service.config import DatabricksParams
from embedding_service.lakehouse import RemoteRun, marked_json
from embedding_service.pipeline.probe_compute import MARKER, probe, report

PARAMS = DatabricksParams(
    catalog="workspace",
    schema="embedding_service",
    volume="landing",
    products_table="products",
    embeddings_table="product_embeddings",
    model_name="product_category_classifier",
    environment_version="6",
)
RESULT = {
    "machine": {
        "python": "3.12.3",
        "system": "Linux aarch64",
        "cpus": 4,
        "cpus_usable": 4,
        "memory_gb": 15.6,
        "cgroup_memory_max": "max",
        "cgroup_cpu_max": "max 100000",
        "tmp_free_gb": 90.1,
        "runtime": None,
        "pip_index_host": None,
        "proxy_set": False,
    },
    "packages": {"numpy": "2.3.4", "torch": None},
    "network": {
        "pypi.org": {"ok": True, "status": 200, "host": "pypi.org", "ms": 40},
        "huggingface.co (api)": {"ok": False, "error": "URLError: timed out", "ms": 15000},
    },
    "spark": {"ok": True, "version": "4.1.0", "rows": 20000, "seconds": 2.5},
}


def finished(logs: str) -> RemoteRun:
    return RemoteRun(
        state="SUCCESS",
        logs=logs,
        error="",
        queue_seconds=0,
        setup_seconds=12,
        execution_seconds=30,
    )


class FakeLake:
    def __init__(self, logs: str, file: bytes | None = None) -> None:
        self.logs = logs
        self.file = file
        self.parameters: list[str] = []

    def run_python_file(self, file, parameters, environment_version, **options) -> RemoteRun:
        self.parameters = parameters
        return finished(self.logs)

    def read_file(self, volume_path: str) -> bytes | None:
        return self.file


def test_the_result_is_the_marked_line_of_the_log():
    logs = f"some warning\n{MARKER}{json.dumps(RESULT)}\nbye\n"

    assert marked_json(logs, MARKER) == RESULT
    assert marked_json("nothing marked here", MARKER) is None


def test_the_probe_is_told_where_to_write_and_which_table_to_read():
    lake = FakeLake(logs=MARKER + json.dumps(RESULT))

    run, result = probe(lake, PARAMS)

    assert lake.parameters == [
        "/Volumes/workspace/embedding_service/landing/probe/result.json",
        "workspace.embedding_service.products",
    ]
    assert run.state == "SUCCESS"
    assert result == RESULT


def test_without_a_log_the_result_comes_from_the_file_in_the_volume():
    lake = FakeLake(logs="", file=json.dumps(RESULT).encode())

    _, result = probe(lake, PARAMS)

    assert result == RESULT


def test_the_report_says_what_is_missing_and_what_is_not_reached():
    text = report(finished(""), RESULT)

    assert "Run: SUCCESS (queue 0s, setup 12s, execution 30s)" in text
    assert "Python 3.12.3 on Linux aarch64, 4 CPUs, 15.6 GB memory" in text
    assert "torch                  not installed" in text
    assert "NOT REACHED: URLError: timed out" in text
    assert "20000 rows read through Spark 4.1.0 into pandas in 2.5 s" in text


def test_the_probe_script_runs_with_the_standard_library_alone(tmp_path, capsys, monkeypatch):
    # The script is sent as one file: it must not import this package.
    path = Path(__file__).parents[1] / "jobs" / "probe.py"
    spec = importlib.util.spec_from_file_location("probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "URLS", {})
    monkeypatch.setattr(module.sys, "argv", ["probe.py", str(tmp_path / "out" / "result.json")])

    module.main()

    printed = marked_json(capsys.readouterr().out, MARKER)
    assert printed == json.loads((tmp_path / "out" / "result.json").read_text())
    assert printed["machine"]["python"].count(".") == 2
    assert set(printed["packages"]) >= {"numpy", "torch", "sentence-transformers"}
    assert printed["network"] == {} and printed["spark"] is None
