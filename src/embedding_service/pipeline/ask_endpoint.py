"""Ask the serving endpoint, and check the answers and the time they take.

The endpoint serves the classifier alone: it takes embeddings, not text. So
this plays the caller. It takes products with the vectors the laptop made
for them, sends the vectors, and compares every answer with the answer of
the same model version loaded on the laptop. Next to that it times the
requests: the first one (which wakes an endpoint that scaled to zero), single
products one after another, and all of them in one request.

The endpoint also counts and times its requests itself and gives the numbers
out in the text format of Prometheus. Read before the first request, they
say how many requests it is provisioned for (0 after it scaled to zero); read
after the last one, they say how long the requests took inside the endpoint,
which splits the time seen here into "the endpoint" and "the way to it".

It writes to nothing in the workspace; a request wakes the endpoint, which
then runs until 30 minutes pass without one.

Run with: uv run python -m embedding_service.pipeline.ask_endpoint
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embedding_service.config import CATALOG_EMBEDDINGS, CATALOG_PRODUCTS
from embedding_service.pipeline.promote_on_databricks import registry_uri, workspace_client
from embedding_service.pipeline.serving_status import declared, status

RESULT = Path("artifacts") / "databricks" / "serving.json"
PRODUCTS = 200
SINGLE_REQUESTS = 20
SEED = 0


def sample(
    count: int = PRODUCTS,
    seed: int = SEED,
    products_file: Path = CATALOG_PRODUCTS,
    embeddings_file: Path = CATALOG_EMBEDDINGS,
) -> tuple[list[str], np.ndarray]:
    """The same products on every run, with the vectors the laptop made for them."""
    ids = pd.read_parquet(products_file, columns=["product_id"])["product_id"]
    rows = np.sort(np.random.default_rng(seed).choice(len(ids), size=count, replace=False))
    return list(ids.iloc[rows]), np.load(embeddings_file)[rows].astype(np.float32)


def ask(
    serving: Any, name: str, vectors: np.ndarray, clock: Callable[[], float] = time.perf_counter
) -> tuple[list[str], float]:
    """One request: the categories of these vectors, and the seconds it took."""
    started = clock()
    response = serving.query(name=name, inputs=vectors.tolist())
    return [str(answer) for answer in response.predictions], clock() - started


def measure(
    serving: Any,
    name: str,
    vectors: np.ndarray,
    singles: int = SINGLE_REQUESTS,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """The first request, then single products one by one, then all in one request."""
    _, first = ask(serving, name, vectors[:1], clock)
    one_by_one = [ask(serving, name, vectors[row : row + 1], clock)[1] for row in range(singles)]
    answers, together = ask(serving, name, vectors, clock)
    return {
        "first_seconds": round(first, 3),
        "single_requests": singles,
        "single_median_seconds": round(statistics.median(one_by_one), 3),
        "single_slowest_seconds": round(max(one_by_one), 3),
        "batch_rows": len(vectors),
        "batch_seconds": round(together, 3),
        "answers": answers,
    }


SAMPLE = re.compile(r"(\w+)\{([^}]*)\}\s+(\S+)")
UPPER_BOUND = re.compile(r'le="([^"]+)"')


def read_metrics(text: str) -> dict[str, Any]:
    """The numbers of the endpoint this command uses, from its Prometheus text."""
    values: dict[str, float] = {}
    buckets: list[tuple[float, float]] = []
    for line in text.splitlines():
        if line.startswith("#") or not (found := SAMPLE.match(line)):
            continue
        name, labels, value = found.groups()
        if name == "request_latency_ms_bucket" and (bound := UPPER_BOUND.search(labels)):
            buckets.append((float(bound.group(1).replace("+Inf", "inf")), float(value)))
        else:
            values[name] = float(value)
    return {
        "provisioned": values.get("provisioned_concurrent_requests_total"),
        "timed": values.get("request_latency_ms_count", 0.0),
        "milliseconds": values.get("request_latency_ms_sum", 0.0),
        "buckets": sorted(buckets),
    }


def metrics(serving: Any, name: str) -> dict[str, Any]:
    return read_metrics(serving.export_metrics(name).contents.read().decode())


def under(buckets: list[tuple[float, float]], share: float) -> float | None:
    """The smallest bound of the histogram that this share of the requests stayed under."""
    total = buckets[-1][1] if buckets else 0
    return next((bound for bound, count in buckets if total and count >= share * total), None)


def inside(
    serving: Any,
    name: str,
    wait_seconds: float = 90,
    pause_seconds: float = 15,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """How long the requests took inside the endpoint, by its own histogram.

    The endpoint reports with a delay, so this asks a few times.
    """
    waited = 0.0
    while True:
        found = metrics(serving, name)
        if found["timed"] or waited >= wait_seconds:
            break
        sleep(pause_seconds)
        waited += pause_seconds
    if not found["timed"]:
        return {"requests": 0}
    return {
        "requests": int(found["timed"]),
        "mean_ms": round(found["milliseconds"] / found["timed"], 2),
        "half_under_ms": under(found["buckets"], 0.5),
        "nearly_all_under_ms": under(found["buckets"], 0.95),
    }


def on_the_laptop(
    model: str, version: str, vectors: np.ndarray, load: Callable[[str], Any] | None = None
) -> tuple[list[str], float]:
    """The answers of the same model version, loaded here; and the time one product takes."""
    if load is None:
        import mlflow

        mlflow.set_registry_uri(registry_uri())
        load = mlflow.sklearn.load_model
    loaded = load(f"models:/{model}/{version}")
    answers = [str(answer) for answer in loaded.predict(vectors)]
    started = time.perf_counter()
    for row in range(len(vectors)):
        loaded.predict(vectors[row : row + 1])
    return answers, (time.perf_counter() - started) / len(vectors)


def describe(result: dict[str, Any]) -> str:
    timed, same, rows = result["timed"], result["same_answers"], result["timed"]["batch_rows"]
    per_product = timed["batch_seconds"] / rows * 1000
    lines = [
        f"Endpoint {result['endpoint']}, version {result['version']}",
        f"  Before the first request:        {result['state_before']}",
        f"  First request, 1 product:        {timed['first_seconds']:.3f} s",
        f"  {timed['single_requests']} requests of 1 product:       median "
        f"{timed['single_median_seconds'] * 1000:.0f} ms, slowest "
        f"{timed['single_slowest_seconds'] * 1000:.0f} ms",
        f"  1 request of {rows} products:      {timed['batch_seconds']:.3f} s "
        f"({per_product:.1f} ms per product)",
        f"  The same model on the laptop:    {result['laptop_seconds_per_product'] * 1000:.2f} ms "
        "per product, no network",
    ]
    if (seen := result.get("inside", {})).get("requests"):
        lines.append(
            f"  Inside the endpoint, by its own count ({seen['requests']} requests): mean "
            f"{seen['mean_ms']} ms, half under {seen['half_under_ms']:g} ms, "
            f"95 % under {seen['nearly_all_under_ms']:g} ms"
        )
    elif "inside" in result:
        lines.append("  Inside the endpoint: its own count showed no request within the wait.")
    lines.append(f"Answers: {same} of {rows} are the answers of the same version on the laptop.")
    if same != rows:
        lines.append("The endpoint and the laptop disagree: the same model, the same vectors.")
    return "\n".join(lines)


def main() -> None:
    from databricks.sdk import WorkspaceClient

    serving = WorkspaceClient().serving_endpoints
    asked = declared()
    found = status(serving, workspace_client(), asked)
    if not found["exists"] or not found["served"]:
        raise SystemExit(f'Endpoint {asked["name"]} serves nothing yet: see "make dbx-serving".')
    (version,) = found["served"]
    ids, vectors = sample()
    provisioned = metrics(serving, asked["name"])["provisioned"]

    timed = measure(serving, asked["name"], vectors)
    expected, seconds = on_the_laptop(asked["model"], version, vectors)
    seen = inside(serving, asked["name"])
    answers = timed.pop("answers")
    result = {
        "asked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "endpoint": asked["name"],
        "model": asked["model"],
        "version": version,
        "state_before": f"{found['ready']}, container {', '.join(found['deployment'])}, "
        f"provisioned for {provisioned:g} requests at a time"
        if provisioned is not None
        else f"{found['ready']}, container {', '.join(found['deployment'])}",
        "inside": seen,
        "timed": timed,
        "laptop_seconds_per_product": seconds,
        "same_answers": sum(a == b for a, b in zip(answers, expected, strict=True)),
        "different": [
            {"product_id": product, "endpoint": a, "laptop": b}
            for product, a, b in zip(ids, answers, expected, strict=True)
            if a != b
        ],
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(describe(result))
    print(f"\nKept in {RESULT}")
    if result["different"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
