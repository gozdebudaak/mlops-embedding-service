import numpy as np
import pandas as pd

from embedding_service.config import ClassifierParams
from embedding_service.pipeline.train_classifier import frequent_class_mask, train_and_evaluate

PARAMS = ClassifierParams(
    label_column="product_type",
    min_class_count=2,
    test_size=0.25,
    seed=0,
    c=10.0,
    max_iter=200,
)


def separable_data(rows_per_class: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated clusters, standing in for embeddings of two categories."""
    rng = np.random.default_rng(0)
    dresses = rng.normal(loc=1.0, scale=0.1, size=(rows_per_class, 8))
    trousers = rng.normal(loc=-1.0, scale=0.1, size=(rows_per_class, 8))
    features = np.vstack([dresses, trousers]).astype(np.float32)
    labels = np.array(["Dress"] * rows_per_class + ["Trousers"] * rows_per_class)
    return features, labels


def test_frequent_class_mask_drops_rare_labels():
    labels = pd.Series(["Dress", "Dress", "Scarf", "Dress"])
    assert frequent_class_mask(labels, min_count=2).tolist() == [True, True, False, True]


def test_model_learns_separable_classes():
    features, labels = separable_data()
    model, metrics, report, x_test = train_and_evaluate(features, labels, PARAMS)
    assert metrics["accuracy"] == 1.0
    assert metrics["classes"] == 2
    assert metrics["test_rows"] == len(x_test) == 20
    assert set(model.predict(x_test)) == {"Dress", "Trousers"}
    assert "Dress" in report


def test_training_is_reproducible():
    features, labels = separable_data()
    first, _, _, x_test = train_and_evaluate(features, labels, PARAMS)
    second, _, _, _ = train_and_evaluate(features, labels, PARAMS)
    assert np.allclose(first.coef_, second.coef_)
    assert (first.predict(x_test) == second.predict(x_test)).all()
