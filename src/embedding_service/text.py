"""Text preprocessing shared by the batch job and the inference service.

Both sides must build the model input in exactly the same way, otherwise
query vectors and catalog vectors are not comparable. Any change to
build_text must bump TEXT_TEMPLATE_VERSION and re-run the batch job.
"""

from __future__ import annotations

TEXT_TEMPLATE_VERSION = "v1"


def _clean(value: str | None) -> str:
    """Collapse whitespace; treat None as empty."""
    return " ".join((value or "").split())


def build_text(name: str | None, description: str | None) -> str:
    """Combine a product name and description into one model input."""
    name, description = _clean(name), _clean(description)
    if name and description:
        return f"{name}. {description}"
    return name or description
