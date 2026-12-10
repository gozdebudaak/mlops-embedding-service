import numpy as np
import pandas as pd

from embedding_service.pipeline.ask_endpoint import ask, describe, measure, on_the_laptop, sample


class Response:
    def __init__(self, predictions: list[str]) -> None:
        self.predictions = predictions


class Serving:
    """Answers with the sign of the first number; remembers what it was sent."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, list]] = []

    def query(self, name: str, inputs: list) -> Response:
        self.requests.append((name, inputs))
        return Response(["plus" if row[0] > 0 else "minus" for row in inputs])


class Clock:
    """Each request takes the next duration of the list."""

    def __init__(self, durations: list[float]) -> None:
        self.durations, self.now, self.started = durations, 0.0, False

    def __call__(self) -> float:
        if self.started:
            self.now += self.durations.pop(0)
        self.started = not self.started
        return self.now


class Model:
    def predict(self, vectors: np.ndarray) -> np.ndarray:
        return np.array(["plus" if row[0] > 0 else "minus" for row in vectors])


VECTORS = np.array([[1.0, 0.0], [-1.0, 0.0], [2.0, 0.0]], dtype=np.float32)


def test_a_request_sends_the_vectors_as_lists_under_inputs():
    serving = Serving()

    answers, seconds = ask(serving, "endpoint", VECTORS, Clock([0.25]))

    assert serving.requests == [("endpoint", [[1.0, 0.0], [-1.0, 0.0], [2.0, 0.0]])]
    assert answers == ["plus", "minus", "plus"]
    assert seconds == 0.25


def test_the_first_request_is_timed_apart_from_the_ones_after_it():
    serving = Serving()
    # A start from zero, then three quick requests, then all products in one.
    clock = Clock([12.0, 0.08, 0.06, 0.2, 0.3])

    timed = measure(serving, "endpoint", VECTORS, singles=3, clock=clock)

    assert [len(inputs) for _, inputs in serving.requests] == [1, 1, 1, 1, 3]
    assert timed == {
        "first_seconds": 12.0,
        "single_requests": 3,
        "single_median_seconds": 0.08,
        "single_slowest_seconds": 0.2,
        "batch_rows": 3,
        "batch_seconds": 0.3,
        "answers": ["plus", "minus", "plus"],
    }


def test_the_same_version_is_loaded_on_the_laptop():
    loaded = []

    def load(uri: str) -> Model:
        loaded.append(uri)
        return Model()

    answers, seconds = on_the_laptop("workspace.schema.model", "3", VECTORS, load)

    assert loaded == ["models:/workspace.schema.model/3"]
    assert answers == ["plus", "minus", "plus"]
    assert seconds >= 0


def test_the_sample_is_the_same_on_every_run_and_keeps_products_with_their_vectors(tmp_path):
    ids = [f"{number:04d}" for number in range(50)]
    pd.DataFrame({"product_id": ids, "name": ids}).to_parquet(tmp_path / "products.parquet")
    np.save(tmp_path / "embeddings.npy", np.arange(100, dtype=np.float64).reshape(50, 2))
    files = (tmp_path / "products.parquet", tmp_path / "embeddings.npy")

    first_ids, first = sample(5, 0, *files)
    again_ids, again = sample(5, 0, *files)

    assert first_ids == again_ids and np.array_equal(first, again)
    assert len(set(first_ids)) == 5 and first.dtype == np.float32
    # Row n of the vectors belongs to product n.
    assert [int(vector[0]) // 2 for vector in first] == [int(product) for product in first_ids]


def result(same: int) -> dict:
    return {
        "endpoint": "endpoint",
        "version": "1",
        "state_before": "READY, container DEPLOYMENT_READY",
        "timed": {
            "first_seconds": 12.0,
            "single_requests": 20,
            "single_median_seconds": 0.08,
            "single_slowest_seconds": 0.2,
            "batch_rows": 200,
            "batch_seconds": 0.3,
        },
        "laptop_seconds_per_product": 0.00012,
        "same_answers": same,
    }


def test_the_report_shows_the_times_and_the_agreement():
    text = describe(result(200))

    assert "First request, 1 product:        12.000 s" in text
    assert "median 80 ms, slowest 200 ms" in text
    assert "1 request of 200 products:      0.300 s (1.5 ms per product)" in text
    assert "0.12 ms per product, no network" in text
    assert "Answers: 200 of 200 are the answers of the same version on the laptop." in text
    assert "disagree" not in text


def test_a_disagreement_is_said_plainly():
    assert "The endpoint and the laptop disagree" in describe(result(199))
