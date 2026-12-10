"""How fast a machine embeds: the same texts with 1, 2, 4 ... threads.

The embedding job makes about 70 vectors a second on serverless compute and
about 750 on the laptop. This measures where that goes: how fast one thread
is on each machine, and how much more threads add. The same function runs on
both: here with "make benchmark", there with "make dbx-benchmark".

Run with: uv run python -m embedding_service.benchmark
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from embedding_service.config import EmbeddingParams, load_params
from embedding_service.embedding_table import default_embedder, product_texts

PRODUCTS = 500
REPEATS = 2
PRODUCTS_FILE = Path("data") / "products.parquet"
LAPTOP_RESULT = Path("artifacts") / "benchmark" / "laptop.json"
DATABRICKS_RESULT = Path("artifacts") / "databricks" / "benchmark.json"

# "CPU part" of /proc/cpuinfo on ARM servers -> the name of the core design.
ARM_CORES = {
    "0xd0c": "Neoverse N1",
    "0xd40": "Neoverse V1",
    "0xd49": "Neoverse N2",
    "0xd4f": "Neoverse V2",
}


def first_line(path: str) -> str | None:
    try:
        return Path(path).read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def cpu_model() -> str:
    """The processor as the system names it; ARM servers give a part number."""
    if platform.system() == "Darwin":
        done = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        return done.stdout.strip() or "unknown"
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return "unknown"
    fields = dict(line.split(":", 1) for line in lines if ":" in line)
    fields = {key.strip(): value.strip() for key, value in fields.items()}
    if "model name" in fields:
        return fields["model name"]
    part = fields.get("CPU part", "unknown")
    return f"{ARM_CORES.get(part, 'ARM core')} (part {part})"


def machine() -> dict[str, Any]:
    """What limits the work: the cores this process sees and may use."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {
        "system": f"{platform.system()} {platform.machine()}",
        "cpu": cpu_model(),
        "cpus": os.cpu_count(),
        "cpus_usable": usable,
        # "max 100000" means no limit below the cores; "200000 100000" two cores' worth.
        "cgroup_cpu_max": first_line("/sys/fs/cgroup/cpu.max"),
    }


BUILD_SETTINGS = ("BLAS_INFO", "LAPACK_INFO", "USE_MKLDNN", "USE_OPENMP")


def torch_build(config: str) -> dict[str, str]:
    """Which math libraries this build of torch calls, from torch.__config__.show().

    The same version of torch is another program on another platform: the
    matrix products go to whatever library the wheel was built with.
    """
    found = dict(re.findall(r"(\w+)=([^,\s]+)", config))
    return {name.lower(): found.get(name, "unknown") for name in BUILD_SETTINGS}


def thread_counts(default: int) -> list[int]:
    """1, 2, 4 ... up to what the library would use by itself, and that number."""
    return sorted({count for count in (1, 2, 4, 8) if count <= default} | {default})


def measure(
    texts: list[str],
    embedder: Any,
    counts: list[int],
    set_threads: Callable[[int], None],
    clock: Callable[[], float] = time.perf_counter,
    repeats: int = REPEATS,
    cpu_clock: Callable[[], float] = time.process_time,
) -> list[dict[str, Any]]:
    """Embed the same texts with each number of threads; keep the best time.

    Next to the time on the wall, the processor time of all threads of this
    process: 4.0 processor seconds per second means four cores were busy,
    1.0 that one was, however many threads were asked for.
    """
    rows = []
    for count in counts:
        set_threads(count)
        # The first call after a change pays for starting the threads.
        embedder.encode(texts[:8])
        timed = []
        for _ in range(repeats):
            started, cpu_started = clock(), cpu_clock()
            embedder.encode(texts)
            timed.append((clock() - started, cpu_clock() - cpu_started))
        best, cpu = min(timed)
        rows.append(
            {
                "threads": count,
                "seconds": round(best, 2),
                "per_second": round(len(texts) / best, 1),
                "cpu_per_second": round(cpu / best, 1),
            }
        )
    return rows


# Work for one core that needs no library: the same in every process.
BURN = "sum(number * number for number in range(10_000_000))"


def burn_together(processes: int) -> float:
    """Seconds until that many Python processes have each done the same work."""
    started = time.perf_counter()
    running = [subprocess.Popen([sys.executable, "-c", BURN]) for _ in range(processes)]
    for process in running:
        process.wait()
    return time.perf_counter() - started


def core_scaling(
    counts: list[int], run: Callable[[int], float] = burn_together
) -> list[dict[str, Any]]:
    """Does the machine do four times the work with four processes?

    Independent of torch and of threads: if four processes take as long as
    one, the four cores are real; if they take four times as long, the
    "4 CPUs" are one core's worth.
    """
    alone = run(1)
    rows = []
    for count in counts:
        seconds = alone if count == 1 else run(count)
        rows.append(
            {
                "processes": count,
                "seconds": round(seconds, 2),
                "work_per_second": round(count * alone / seconds, 1),
            }
        )
    return rows


def benchmark(
    texts: list[str],
    params: EmbeddingParams,
    load_embedder: Callable[[EmbeddingParams], Any] = default_embedder,
) -> dict[str, Any]:
    import torch  # heavy; only the machine that measures needs it

    default = torch.get_num_threads()
    cores = core_scaling(thread_counts(default))
    embedder = load_embedder(params)
    rows = measure(texts, embedder, thread_counts(default), torch.set_num_threads)
    torch.set_num_threads(default)
    return {
        "machine": machine(),
        "texts": len(texts),
        # The same texts on both machines, or the numbers are not comparable.
        "texts_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
        "batch_size": params.batch_size,
        "torch": torch.__version__,
        "torch_build": torch_build(torch.__config__.show()),
        "default_threads": default,
        "measurements": rows,
        "core_scaling": cores,
    }


def describe(result: dict[str, Any]) -> str:
    box = result["machine"]
    lines = [
        f"{box['cpu']}, {box['system']}: {box['cpus']} CPUs "
        f"({box['cpus_usable'] or 'all'} usable, cgroup limit {box['cgroup_cpu_max'] or 'none'})",
        f"torch {result['torch']} uses {result['default_threads']} threads by itself; "
        f"{result['texts']} texts, batches of {result['batch_size']}",
    ]
    build = ", ".join(f"{name} {value}" for name, value in result["torch_build"].items())
    lines.append(f"torch was built with: {build}")
    one = result["measurements"][0]["per_second"]
    for row in result["measurements"]:
        busy = f", {row['cpu_per_second']} cores busy" if "cpu_per_second" in row else ""
        lines.append(
            f"  {row['threads']:>2} threads: {row['per_second']:>7.1f} texts/s "
            f"({row['per_second'] / one:.1f} times one thread{busy})"
        )
    if result.get("core_scaling"):
        lines.append("Plain Python work, the same in every process:")
        for row in result["core_scaling"]:
            lines.append(
                f"  {row['processes']:>2} processes: {row['seconds']:>5.2f} s "
                f"({row['work_per_second']} times the work of one per second)"
            )
    return "\n".join(lines)


def compare(laptop: dict[str, Any], remote: dict[str, Any]) -> str:
    """The two machines side by side, where both measured the same number of threads."""
    if laptop["texts_sha256"] != remote["texts_sha256"]:
        return "The two machines embedded different texts: the numbers cannot be compared."
    here = {row["threads"]: row["per_second"] for row in laptop["measurements"]}
    there = {row["threads"]: row["per_second"] for row in remote["measurements"]}
    lines = ["Threads   laptop texts/s   Databricks texts/s   laptop is"]
    for count in sorted(set(here) & set(there)):
        lines.append(
            f"{count:>7}   {here[count]:>14.1f}   {there[count]:>18.1f}   "
            f"{here[count] / there[count]:.1f} times faster"
        )
    best_here, best_there = max(here.values()), max(there.values())
    ratio = best_here / best_there
    lines.append(f"   best   {best_here:>14.1f}   {best_there:>18.1f}   {ratio:.1f} times faster")
    return "\n".join(lines)


def local_texts(count: int = PRODUCTS, products_file: Path = PRODUCTS_FILE) -> list[str]:
    """The first products by id: the same ones the job on Databricks reads."""
    products = pd.read_parquet(products_file).sort_values("product_id").head(count)
    return product_texts(products)


def main() -> None:
    if not PRODUCTS_FILE.exists():
        raise SystemExit(f'No {PRODUCTS_FILE}: run "make data" first.')
    result = benchmark(local_texts(), load_params().embedding)
    LAPTOP_RESULT.parent.mkdir(parents=True, exist_ok=True)
    LAPTOP_RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(describe(result))
    print(f"\nKept in {LAPTOP_RESULT}")
    if DATABRICKS_RESULT.exists():
        print("\n" + compare(result, json.loads(DATABRICKS_RESULT.read_text())))


if __name__ == "__main__":
    main()
