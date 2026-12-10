from pathlib import Path

import pandas as pd

from embedding_service.benchmark import (
    burn_together,
    compare,
    core_scaling,
    describe,
    local_texts,
    machine,
    measure,
    thread_counts,
    torch_build,
)
from embedding_service.pipeline import benchmark_on_databricks, embed_on_databricks
from embedding_service.text import build_text

ROOT = Path(__file__).parents[1]


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def encode(self, texts: list[str]) -> None:
        self.calls.append(len(texts))


class FakeClock:
    """Each timed call takes what the test says: one number per measurement."""

    def __init__(self, durations: list[float]) -> None:
        self.ticks = [tick for duration in durations for tick in (0.0, duration)]

    def __call__(self) -> float:
        return self.ticks.pop(0)


def result(per_second: dict[int, float], texts: str = "a") -> dict:
    return {
        "machine": {
            "cpu": "Some CPU",
            "system": "Linux aarch64",
            "cpus": 4,
            "cpus_usable": 4,
            "cgroup_cpu_max": "max 100000",
        },
        "texts": 500,
        "texts_sha256": texts,
        "batch_size": 64,
        "torch": "2.15.0+cpu",
        "torch_build": {"blas_info": "open", "lapack_info": "open"},
        "default_threads": max(per_second),
        "measurements": [
            {"threads": count, "seconds": 1.0, "per_second": rate}
            for count, rate in per_second.items()
        ],
    }


def test_the_threads_tried_end_at_what_the_library_uses_by_itself():
    assert thread_counts(4) == [1, 2, 4]
    assert thread_counts(6) == [1, 2, 4, 6]
    assert thread_counts(1) == [1]


def test_each_thread_count_is_warmed_up_and_the_best_time_counts():
    embedder, threads = FakeEmbedder(), []
    texts = [f"text {number}" for number in range(100)]
    clock = FakeClock([4.0, 2.0, 1.0, 1.25])
    # Processor time of all threads: one core busy, then two.
    cpu_clock = FakeClock([4.0, 2.0, 2.0, 2.5])

    rows = measure(texts, embedder, [1, 2], threads.append, clock, 2, cpu_clock)

    assert threads == [1, 2]
    # Per thread count: a small call that is not timed, then the timed ones.
    assert embedder.calls == [8, 100, 100, 8, 100, 100]
    assert rows == [
        {"threads": 1, "seconds": 2.0, "per_second": 50.0, "cpu_per_second": 1.0},
        {"threads": 2, "seconds": 1.0, "per_second": 100.0, "cpu_per_second": 2.0},
    ]


def test_real_cores_do_more_work_with_more_processes_and_shared_ones_do_not():
    real = core_scaling([1, 2, 4], run=lambda processes: 2.0)
    one_core = core_scaling([1, 2, 4], run=lambda processes: 2.0 * processes)

    assert [row["work_per_second"] for row in real] == [1.0, 2.0, 4.0]
    assert [row["work_per_second"] for row in one_core] == [1.0, 1.0, 1.0]
    assert one_core[2] == {"processes": 4, "seconds": 8.0, "work_per_second": 1.0}


def test_the_same_work_runs_in_separate_processes():
    assert burn_together(2) > 0


def test_the_build_settings_of_torch_are_read_from_its_own_description():
    config = "  - Build settings: BLAS_INFO=accelerate, BUILD_TYPE=Release, USE_OPENMP=ON, "

    assert torch_build(config) == {
        "blas_info": "accelerate",
        "lapack_info": "unknown",
        "use_mkldnn": "unknown",
        "use_openmp": "ON",
    }


def test_the_machine_says_how_many_cores_it_has():
    box = machine()

    assert box["cpus"] >= 1 and box["cpu"] and box["system"]
    assert set(box) == {"system", "cpu", "cpus", "cpus_usable", "cgroup_cpu_max"}


def test_the_report_shows_what_more_threads_add():
    text = describe(result({1: 40.0, 2: 60.0, 4: 70.0}))

    assert "Some CPU, Linux aarch64: 4 CPUs (4 usable, cgroup limit max 100000)" in text
    assert "blas_info open" in text
    assert " 4 threads:    70.0 texts/s (1.8 times one thread)" in text
    assert "processes" not in text  # a result from before the cores were measured


def test_the_report_shows_how_many_cores_were_busy_and_whether_they_are_real():
    measured = result({1: 40.0, 4: 42.0})
    measured["measurements"][1]["cpu_per_second"] = 3.9
    measured["core_scaling"] = [{"processes": 4, "seconds": 8.0, "work_per_second": 1.0}]

    text = describe(measured)

    assert "(1.1 times one thread, 3.9 cores busy)" in text
    assert " 4 processes:  8.00 s (1.0 times the work of one per second)" in text


def test_the_machines_are_compared_thread_for_thread():
    text = compare(result({1: 400.0, 2: 600.0, 6: 720.0}), result({1: 40.0, 2: 60.0, 4: 72.0}))

    lines = text.splitlines()
    assert len(lines) == 4  # header, the two thread counts both measured, the best of each
    assert lines[1].split() == ["1", "400.0", "40.0", "10.0", "times", "faster"]
    assert lines[3].split()[:3] == ["best", "720.0", "72.0"]


def test_other_texts_are_not_compared():
    assert "different texts" in compare(result({1: 1.0}, "a"), result({1: 1.0}, "b"))


def test_the_laptop_reads_the_first_products_by_id(tmp_path):
    frame = pd.DataFrame(
        {"product_id": ["b", "a", "c"], "name": ["B", "A", "C"], "description": [None, "x", "y"]}
    )
    frame.to_parquet(tmp_path / "products.parquet")

    assert local_texts(2, tmp_path / "products.parquet") == [
        build_text("A", "x"),
        build_text("B", None),
    ]


def test_the_run_on_databricks_measures_the_code_of_the_embedding_job(monkeypatch):
    seen = {}

    class FakeRun:
        state, logs = "SUCCESS", 'BENCHMARK_RESULT {"texts": 500}'

    class FakeLake:
        def run_python_file(self, file, **options):
            seen.update(options, file=file)
            return FakeRun()

    params = benchmark_on_databricks.load_params(ROOT / "params.yaml").databricks
    _, measured = benchmark_on_databricks.run_benchmark(FakeLake(), params)

    assert measured == {"texts": 500}
    assert (ROOT / seen["file"]).is_file()
    assert seen["dependencies"] == embed_on_databricks.job_dependencies()
    passed = dict(zip(seen["parameters"][::2], seen["parameters"][1::2], strict=True))
    assert passed["--products"] == "500" and passed["--schema"] == params.schema
    source = (ROOT / seen["file"]).read_text()
    assert all(f'"{flag}"' in source for flag in passed)
