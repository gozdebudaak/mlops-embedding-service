"""Step 2: batch embedding job over the product catalog.

Output: artifacts/catalog/ with the vectors, the matching product rows and a
manifest that names the model, data and code that produced them. The same
folder is logged to MLflow as the artifacts of an "embed-catalog" run.

Run with: uv run python -m embedding_service.pipeline.embed_catalog
"""

from __future__ import annotations

import time

import mlflow
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from embedding_service.config import (
    CATALOG_DIR,
    CATALOG_EMBEDDINGS,
    CATALOG_MANIFEST,
    CATALOG_PRODUCTS,
    PRODUCTS_FILE,
    PRODUCTS_MANIFEST,
    EmbeddingParams,
    flatten,
    load_params,
)
from embedding_service.lineage import (
    content_sha256,
    file_sha256,
    git_state,
    library_versions,
    read_json,
    write_json,
)
from embedding_service.text import TEXT_TEMPLATE_VERSION, build_text
from embedding_service.tracking import configure_mlflow


def load_model(params: EmbeddingParams) -> SentenceTransformer:
    """Load the pinned embedding model on CPU, as production will run it."""
    return SentenceTransformer(params.model_name, revision=params.model_revision, device="cpu")


def embed_texts(
    model: SentenceTransformer, texts: list[str], params: EmbeddingParams
) -> np.ndarray:
    """Encode texts into a float32 matrix with one row per text."""
    vectors = model.encode(
        texts,
        batch_size=params.batch_size,
        normalize_embeddings=params.normalize,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def main() -> None:
    params = load_params()
    products = pd.read_parquet(PRODUCTS_FILE)
    data_manifest = read_json(PRODUCTS_MANIFEST)
    if content_sha256(products) != data_manifest["content_sha256"]:
        raise SystemExit(f"{PRODUCTS_FILE} does not match its manifest; re-run prepare_data.")

    texts = [
        build_text(name, description)
        for name, description in zip(products["name"], products["description"], strict=True)
    ]
    git = git_state()

    configure_mlflow(params.mlflow.experiment_name)
    with mlflow.start_run(run_name="embed-catalog") as run:
        mlflow.set_tags(
            {
                "step": "embed-catalog",
                "git_commit": git["commit"],
                "git_dirty": git["dirty"],
                "data_content_sha256": data_manifest["content_sha256"],
            }
        )
        mlflow.log_params(
            {
                **flatten("data", params.data),
                **flatten("embedding", params.embedding),
                "text_template_version": TEXT_TEMPLATE_VERSION,
            }
        )

        started = time.perf_counter()
        model = load_model(params.embedding)
        model_load_seconds = time.perf_counter() - started

        started = time.perf_counter()
        embeddings = embed_texts(model, texts, params.embedding)
        embed_seconds = time.perf_counter() - started

        CATALOG_DIR.mkdir(parents=True, exist_ok=True)
        np.save(CATALOG_EMBEDDINGS, embeddings)
        products.to_parquet(CATALOG_PRODUCTS, index=False)
        manifest = {
            "mlflow_run_id": run.info.run_id,
            "embedding_model": {
                "name": params.embedding.model_name,
                "revision": params.embedding.model_revision,
                "dimension": int(embeddings.shape[1]),
                "normalize": params.embedding.normalize,
                "max_seq_length": int(model.max_seq_length),
            },
            "text_template_version": TEXT_TEMPLATE_VERSION,
            "data": data_manifest,
            "rows": int(embeddings.shape[0]),
            "embeddings_sha256": file_sha256(CATALOG_EMBEDDINGS),
            "git": git,
            "libraries": library_versions(),
        }
        write_json(CATALOG_MANIFEST, manifest)

        mlflow.log_metrics(
            {
                "products": embeddings.shape[0],
                "embedding_dimension": embeddings.shape[1],
                "model_load_seconds": model_load_seconds,
                "embed_seconds": embed_seconds,
                "products_per_second": embeddings.shape[0] / embed_seconds,
            }
        )
        mlflow.log_artifacts(str(CATALOG_DIR), artifact_path="catalog")

    print(
        f"Embedded {embeddings.shape[0]} products into {embeddings.shape[1]} dimensions "
        f"in {embed_seconds:.1f}s ({embeddings.shape[0] / embed_seconds:.0f} products/s)"
    )
    print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
