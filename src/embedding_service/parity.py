"""Parity check: does a running service give a product the same vector as the batch job?

Sends a sample of catalog products to /embed and compares every answer with
the vector the batch job stored for that product. Exits with status 1 when
they differ, so it can run as a smoke test after a deployment.

Run with: uv run python -m embedding_service.parity --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import urllib.request

import numpy as np
import pandas as pd

from embedding_service.config import CATALOG_EMBEDDINGS, CATALOG_MANIFEST, CATALOG_PRODUCTS
from embedding_service.lineage import read_json

# Identical code gives a cosine of 1.0 up to float noise (about 1e-7).
# The smallest text change we measured (another separator) gave 0.98 on average.
MIN_COSINE = 0.9999


def cosine_per_row(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine similarity between matching rows of two matrices."""
    norms = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.sum(left * right, axis=1) / norms


def has_parity(cosines: np.ndarray, min_cosine: float = MIN_COSINE) -> bool:
    """True when every compared product has the same vector on both sides."""
    return bool(np.all(cosines >= min_cosine))


def embed_remote(url: str, name: str, description: str | None) -> dict:
    """Ask the service for the vector of one product."""
    body = json.dumps({"name": name, "description": description}).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/embed", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the service")
    parser.add_argument("--sample", type=int, default=50, help="Number of products to compare")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the product sample")
    args = parser.parse_args()

    products = pd.read_parquet(CATALOG_PRODUCTS)
    catalog = np.load(CATALOG_EMBEDDINGS)
    manifest = read_json(CATALOG_MANIFEST)
    rows = np.random.default_rng(args.seed).choice(len(products), size=args.sample, replace=False)

    answers = [
        embed_remote(args.url, products["name"].iloc[row], products["description"].iloc[row])
        for row in rows
    ]
    service_vectors = np.array([answer["embedding"] for answer in answers], dtype=np.float32)
    cosines = cosine_per_row(service_vectors, catalog[rows])

    # What each side says it was built with: explains a failure, does not decide it.
    catalog_model = manifest["embedding_model"]["revision"]
    print(f"Catalog: model {catalog_model[:12]}, text template {manifest['text_template_version']}")
    print(
        f"Service: model {answers[0]['embedding_model_revision'][:12]}, "
        f"text template {answers[0]['text_template_version']}"
    )
    print(
        f"Compared {len(rows)} products: "
        f"min cosine {cosines.min():.6f}, mean {cosines.mean():.6f} (required {MIN_COSINE})"
    )

    if not has_parity(cosines):
        worst = rows[int(np.argmin(cosines))]
        print(f"Largest difference: {products['name'].iloc[worst]!r} (row {worst})")
        raise SystemExit("FAIL: the service and the batch job build different vectors.")
    print("PASS: the service and the batch job build the same vectors.")


if __name__ == "__main__":
    main()
