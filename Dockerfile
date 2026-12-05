# syntax=docker/dockerfile:1

# Image of the inference service.
#
# Two stages. The build stage has the tool that installs things (uv) and does
# the downloads. The runtime stage is what ships: Python, the installed
# packages, the embedding model and the service code.
#
# The runtime stage has one layer per thing that changes at its own pace,
# from "changes rarely" to "changes often":
#   1. dependencies    (changes when uv.lock changes)       about 1.7 GB
#   2. embedding model (changes when params.yaml changes)   about 90 MB
#   3. service code    (changes with most commits)          under 1 MB
# A code change then builds, pushes and pulls only the last layer.

ARG PYTHON_IMAGE=python:3.12.16-slim-trixie

# ---------------------------------------------------------------- build stage
FROM ${PYTHON_IMAGE} AS build

# uv is copied from its official image, pinned to the version used locally.
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv

# UV_COMPILE_BYTECODE: write the .pyc files at build time. The container runs
# as a user that cannot write them, so without this Python would compile every
# module again at every start (measured: about 9 s instead of about 4 s to
# import the service and load the model).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies: only the run-time list, exactly as locked. The project itself
# is not installed here, so this environment depends on uv.lock alone.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# The embedding model pinned in params.yaml, downloaded into the image.
# A pod then starts without calling Hugging Face.
ENV HF_HOME=/opt/huggingface
COPY params.yaml ./
RUN /app/.venv/bin/python - <<'EOF'
import yaml
from sentence_transformers import SentenceTransformer

pinned = yaml.safe_load(open("params.yaml"))["embedding"]
SentenceTransformer(pinned["model_name"], revision=pinned["model_revision"], device="cpu")
EOF

# Self-test: load the model the way the service does, with downloads switched
# off. If the image cannot do this, the build fails here and not in a pod.
COPY src/embedding_service ./embedding_service
RUN HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /app/.venv/bin/python -c \
    "from embedding_service.service.app import load_embedder; load_embedder()"

# -------------------------------------------------------------- runtime stage
FROM ${PYTHON_IMAGE}

# A user without root rights, with a fixed numeric ID: Kubernetes can only
# verify "runAsNonRoot" against a number.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp app

WORKDIR /app

# 1. Dependencies.
COPY --from=build /app/.venv /app/.venv
# 2. Embedding model.
COPY --from=build /opt/huggingface /opt/huggingface
# 3. Service code and its parameters, taken from the stage that tested them.
COPY --from=build /app/params.yaml /app/params.yaml
COPY --from=build /app/embedding_service /app/embedding_service

# HF_HUB_OFFLINE: never call Hugging Face; a model missing from the image is
# an error at startup instead of a silent download.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app \
    HF_HOME=/opt/huggingface \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1

USER 10001:10001
EXPOSE 8000

# Exec form: uvicorn is process 1 and receives SIGTERM directly, so the
# container stops gracefully.
CMD ["uvicorn", "embedding_service.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
