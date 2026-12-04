"""Step 3: train a simple category classifier on the catalog embeddings.

The model is logged to MLflow, registered as a new version and tagged with
its lineage (embedding model, data hash, catalog run, git commit). The new
version gets the alias "candidate"; promotion to "champion" is a separate,
explicit step (see promote.py).

Run with: uv run python -m embedding_service.pipeline.train_classifier
"""

from __future__ import annotations

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from embedding_service.config import (
    CATALOG_EMBEDDINGS,
    CATALOG_MANIFEST,
    CATALOG_PRODUCTS,
    ClassifierParams,
    flatten,
    load_params,
)
from embedding_service.lineage import git_state, read_json
from embedding_service.tracking import configure_mlflow

CANDIDATE_ALIAS = "candidate"


def frequent_class_mask(labels: pd.Series, min_count: int) -> np.ndarray:
    """True for rows whose label has at least min_count examples."""
    counts = labels.value_counts()
    return labels.isin(counts[counts >= min_count].index).to_numpy()


def train_and_evaluate(
    features: np.ndarray, labels: np.ndarray, params: ClassifierParams
) -> tuple[LogisticRegression, dict[str, float], str, np.ndarray]:
    """Fit on a stratified train split and score on the held-out split."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=params.test_size,
        random_state=params.seed,
        stratify=labels,
    )
    model = LogisticRegression(C=params.c, max_iter=params.max_iter)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "train_rows": float(len(x_train)),
        "test_rows": float(len(x_test)),
        "classes": float(len(model.classes_)),
    }
    report = classification_report(y_test, predictions, zero_division=0)
    return model, metrics, report, x_test


def main() -> None:
    params = load_params()
    manifest = read_json(CATALOG_MANIFEST)
    embedding_model = manifest["embedding_model"]
    if (embedding_model["name"], embedding_model["revision"]) != (
        params.embedding.model_name,
        params.embedding.model_revision,
    ):
        raise SystemExit("Catalog embeddings were built with another model; re-run embed_catalog.")

    embeddings = np.load(CATALOG_EMBEDDINGS)
    products = pd.read_parquet(CATALOG_PRODUCTS)
    labels = products[params.classifier.label_column]
    mask = frequent_class_mask(labels, params.classifier.min_class_count)
    git = git_state()
    lineage = {
        "embedding_model_name": embedding_model["name"],
        "embedding_model_revision": embedding_model["revision"],
        "embedding_dimension": str(embedding_model["dimension"]),
        "text_template_version": manifest["text_template_version"],
        "catalog_run_id": manifest["mlflow_run_id"],
        "data_content_sha256": manifest["data"]["content_sha256"],
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
    }

    configure_mlflow(params.mlflow.experiment_name)
    with mlflow.start_run(run_name="train-classifier") as run:
        mlflow.set_tags({"step": "train-classifier", **lineage})
        mlflow.log_params(flatten("classifier", params.classifier))

        model, metrics, report, x_test = train_and_evaluate(
            embeddings[mask], labels[mask].to_numpy(dtype=str), params.classifier
        )
        metrics["excluded_rare_rows"] = float((~mask).sum())
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")

        sample = x_test[:5]
        model_info = mlflow.sklearn.log_model(
            model,
            name="classifier",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            registered_model_name=params.mlflow.registered_model_name,
        )

    # Copy the lineage onto the registered version, so the registry alone
    # answers "what produced this model" without opening the run.
    client = MlflowClient()
    name = params.mlflow.registered_model_name
    version = str(model_info.registered_model_version)
    for key, value in lineage.items():
        client.set_model_version_tag(name, version, key, value)
    client.set_registered_model_alias(name, CANDIDATE_ALIAS, version)

    print(
        f"accuracy={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f} "
        f"classes={int(metrics['classes'])} test_rows={int(metrics['test_rows'])}"
    )
    print(f"Registered {name} version {version} with alias '{CANDIDATE_ALIAS}'")
    print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
