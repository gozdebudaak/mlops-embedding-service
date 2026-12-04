"""Typed access to params.yaml, the single source of pipeline parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PARAMS_PATH = Path("params.yaml")

# Local working directories. Both are git-ignored: their content is rebuilt
# by the pipeline and stored in MLflow, never committed.
DATA_DIR = Path("data")
PRODUCTS_FILE = DATA_DIR / "products.parquet"
PRODUCTS_MANIFEST = DATA_DIR / "products.manifest.json"

CATALOG_DIR = Path("artifacts") / "catalog"
CATALOG_EMBEDDINGS = CATALOG_DIR / "embeddings.npy"
CATALOG_PRODUCTS = CATALOG_DIR / "products.parquet"
CATALOG_MANIFEST = CATALOG_DIR / "manifest.json"


@dataclass(frozen=True)
class DataParams:
    source_repo: str
    source_revision: str
    source_file: str
    max_products: int
    seed: int


@dataclass(frozen=True)
class EmbeddingParams:
    model_name: str
    model_revision: str
    batch_size: int
    normalize: bool


@dataclass(frozen=True)
class ClassifierParams:
    label_column: str
    min_class_count: int
    test_size: float
    seed: int
    c: float
    max_iter: int


@dataclass(frozen=True)
class MlflowParams:
    experiment_name: str
    registered_model_name: str


@dataclass(frozen=True)
class Params:
    data: DataParams
    embedding: EmbeddingParams
    classifier: ClassifierParams
    mlflow: MlflowParams


def load_params(path: Path | str = DEFAULT_PARAMS_PATH) -> Params:
    """Read params.yaml; unknown or missing keys fail loudly."""
    raw = yaml.safe_load(Path(path).read_text())
    return Params(
        data=DataParams(**raw["data"]),
        embedding=EmbeddingParams(**raw["embedding"]),
        classifier=ClassifierParams(**raw["classifier"]),
        mlflow=MlflowParams(**raw["mlflow"]),
    )


def flatten(section: str, params: Any) -> dict[str, Any]:
    """Turn one params section into 'section.key' pairs for MLflow."""
    return {f"{section}.{key}": value for key, value in asdict(params).items()}
