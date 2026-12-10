"""Step 3 on Databricks: train the category classifier, register it in Unity Catalog.

This module runs on serverless compute (started by jobs/train_classifier.py).
It reads the embeddings table and the product table, each at one version,
trains with the same function as the training step on the laptop, logs the
run to the MLflow of the workspace and registers the model as a new version
of catalog.schema.model with the alias "candidate".

The version says what it was made from: both tables and their versions, the
key of the vectors, the embedding model, the git commit of the code. The key
of the vectors and the classifier parameters are hashed into one training
key; a run that finds a version with the same key registers nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from threadpoolctl import threadpool_info

from embedding_service.config import ClassifierParams, Params, flatten
from embedding_service.embedding_table import latest_version, properties
from embedding_service.pipeline.train_classifier import frequent_class_mask, train_and_evaluate
from embedding_service.tables import INPUT_PROPERTY, checked_name, full_name
from embedding_service.tracking import CANDIDATE_ALIAS

TRAINING_KEY_TAG = "training_key"


def training_key(vectors_key: str, classifier: ClassifierParams) -> str:
    """One hash for everything that decides the model: the vectors and the parameters."""
    parts = {"vectors": vectors_key, "classifier": asdict(classifier)}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def version_with_key(client: MlflowClient, name: str, key: str) -> str | None:
    """The newest version of the model that was trained from this key, if any."""
    try:
        found = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        return None  # the model does not exist yet
    for number in sorted((int(version.version) for version in found), reverse=True):
        # A search leaves the tags out in Unity Catalog; one version at a time has them.
        if client.get_model_version(name, str(number)).tags.get(TRAINING_KEY_TAG) == key:
            return str(number)
    return None


def record_source_tables(sources: list[tuple[str, int]]) -> str:
    """Tell MLflow which tables the run read, so the catalog can draw table -> model.

    The run and the model are complete without it; what happened is reported.
    """
    try:
        for table, version in sources:
            dataset = mlflow.data.load_delta(table_name=table, version=str(version))
            mlflow.log_input(dataset, context="training")
    except Exception as error:  # noqa: BLE001 - any failure here is reported, not fatal
        return f"not recorded ({type(error).__name__}: {str(error)[:200]})"
    return "recorded"


def thread_pools() -> list[dict[str, Any]]:
    """The thread pools of the numeric libraries, as they are on this machine."""
    return [
        {"library": pool["internal_api"], "threads": pool["num_threads"]}
        for pool in threadpool_info()
    ]


def train_classifier(
    spark: Any,
    params: Params,
    experiment: str,
    git: dict[str, str],
    record_tables: Callable[[list[tuple[str, int]]], str] = record_source_tables,
) -> dict[str, Any]:
    """Make the registered model match the embeddings table; return what happened."""
    names = params.databricks
    embeddings = full_name(names.catalog, names.schema, names.embeddings_table)
    products = full_name(names.catalog, names.schema, names.products_table)
    model_name = full_name(names.catalog, names.schema, names.model_name)
    label = checked_name(params.classifier.label_column)

    made_from = properties(spark, embeddings)
    if made_from.get("embedding_service.model_revision") != params.embedding.model_revision:
        raise RuntimeError(f"{embeddings} was built with another model; run the embedding job.")
    embeddings_version = latest_version(spark, embeddings)
    # The products are read at the version the vectors were made from.
    products_version = int(made_from["embedding_service.source_version"])
    key = training_key(made_from[INPUT_PROPERTY], params.classifier)

    client = MlflowClient()
    if existing := version_with_key(client, model_name, key):
        return {"skipped": True, "model": model_name, "version": existing, "training_key": key}

    started = time.perf_counter()
    frame = spark.sql(
        f"SELECT e.product_id, e.embedding, p.{label} AS label "
        f"FROM {embeddings} VERSION AS OF {embeddings_version} AS e "
        f"JOIN {products} VERSION AS OF {products_version} AS p ON e.product_id = p.product_id "
        f"ORDER BY e.product_id"
    ).toPandas()
    features = np.stack(frame["embedding"].to_numpy()).astype(np.float32)
    mask = frequent_class_mask(frame["label"], params.classifier.min_class_count)
    read_seconds = time.perf_counter() - started

    libraries = {
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "mlflow": mlflow.__version__,
    }
    lineage = {
        "embedding_model_name": made_from["embedding_service.model_name"],
        "embedding_model_revision": made_from["embedding_service.model_revision"],
        "embedding_dimension": made_from["embedding_service.dimension"],
        "text_template_version": made_from["embedding_service.text_template_version"],
        "embeddings_table": embeddings,
        "embeddings_version": str(embeddings_version),
        "embeddings_input_sha256": made_from[INPUT_PROPERTY],
        "products_table": products,
        "products_version": str(products_version),
        "data_content_sha256": made_from["embedding_service.source_content_sha256"],
        "scikit_learn_version": sklearn.__version__,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        TRAINING_KEY_TAG: key,
    }

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="train-classifier") as run:
        mlflow.set_tags({"step": "train-classifier", **lineage})
        mlflow.log_params(flatten("classifier", params.classifier))
        table_lineage = record_tables(
            [(embeddings, embeddings_version), (products, products_version)]
        )

        started = time.perf_counter()
        model, metrics, report, x_test = train_and_evaluate(
            features[mask], frame["label"][mask].to_numpy(dtype=str), params.classifier
        )
        train_seconds = time.perf_counter() - started
        metrics["excluded_rare_rows"] = float((~mask).sum())
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")

        started = time.perf_counter()
        sample = x_test[:5]
        model_info = mlflow.sklearn.log_model(
            model,
            name="classifier",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            registered_model_name=model_name,
        )

    # The lineage goes onto the version as well: the registry alone then
    # answers "what produced this model". The key is the tag a later run looks for.
    version = str(model_info.registered_model_version)
    for tag, value in lineage.items():
        client.set_model_version_tag(model_name, version, tag, value)
    client.set_registered_model_alias(model_name, CANDIDATE_ALIAS, version)
    register_seconds = time.perf_counter() - started

    return {
        "skipped": False,
        "model": model_name,
        "version": version,
        "alias": CANDIDATE_ALIAS,
        "training_key": key,
        "run_id": run.info.run_id,
        "experiment": experiment.rsplit("/", 1)[-1],
        "embeddings_version": embeddings_version,
        "products_version": products_version,
        "metrics": {name: round(value, 6) for name, value in metrics.items()},
        "table_lineage": table_lineage,
        "libraries": libraries,
        "machine": {"cpus": os.cpu_count(), "thread_pools": thread_pools()},
        "seconds": {
            "read": round(read_seconds, 1),
            "train": round(train_seconds, 1),
            "register": round(register_seconds, 1),
        },
    }
