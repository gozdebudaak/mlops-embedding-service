"""Helpers that record where an artifact came from: data, code, environment."""

from __future__ import annotations

import hashlib
import json
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

TRACKED_LIBRARIES = (
    "sentence-transformers",
    "transformers",
    "torch",
    "scikit-learn",
    "numpy",
    "pandas",
    "mlflow",
)


def file_sha256(path: Path | str) -> str:
    """SHA-256 of a file, read in chunks so large files are fine."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """SHA-256 of a table's content (column names, values, row order).

    Independent of the file format, so the same data always gives the same
    hash even if the parquet writer changes.
    """
    digest = hashlib.sha256()
    digest.update(",".join(frame.columns).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def git_state() -> dict[str, str]:
    """Current commit and whether the working tree has uncommitted changes."""

    def run(*args: str) -> str | None:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "commit": commit or "unknown",
        "dirty": "unknown" if status is None else str(bool(status)).lower(),
    }


def library_versions() -> dict[str, str]:
    """Installed versions of the libraries that influence the results."""
    return {name: metadata.version(name) for name in TRACKED_LIBRARIES}


def write_json(path: Path | str, payload: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_json(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
