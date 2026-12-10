"""What the code on the laptop and the code on Databricks agree on about tables.

The names of the table properties that carry lineage, and the checks for
names and values that end up inside SQL text. No imports: this module is
also loaded on serverless compute, where only part of the libraries exist.
"""

from __future__ import annotations

import re

# Set on the product table by the load step.
CONTENT_PROPERTY = "embedding_service.content_sha256"
REVISION_PROPERTY = "embedding_service.source_revision"

# Set on the embeddings table by the embedding job.
INPUT_PROPERTY = "embedding_service.input_sha256"
LANDED_PROPERTY = "embedding_service.landed_file"

# Names and values end up inside SQL text, where the API takes no parameters
# (table names, table properties). They are checked instead of quoted: what
# does not match is refused.
NAME = re.compile(r"[a-z_][a-z0-9_]*")
VALUE = re.compile(r"[A-Za-z0-9._/:+-]+")


def checked_name(name: str) -> str:
    """A catalog, schema, table or column name that is safe inside SQL text."""
    if not NAME.fullmatch(name):
        raise ValueError(f"Not a plain name (a-z, 0-9, _): {name!r}")
    return name


def checked_value(value: str) -> str:
    """A hash, version or path that is safe inside a quoted SQL string."""
    if not VALUE.fullmatch(value):
        raise ValueError(f"Not a plain value (letters, digits, . _ / : + -): {value!r}")
    return value


def full_name(catalog: str, schema: str, table: str) -> str:
    """catalog.schema.table, each part checked."""
    return ".".join(checked_name(part) for part in (catalog, schema, table))
