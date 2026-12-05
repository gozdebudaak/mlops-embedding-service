.PHONY: help data embed train pipeline promote mlflow-ui serve parity image run-image lint format test check

help: ## Show the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

data: ## Step 1: download the pinned dataset and write data/products.parquet
	uv run python -m embedding_service.pipeline.prepare_data

embed: ## Step 2: batch embedding job over the catalog
	uv run python -m embedding_service.pipeline.embed_catalog

train: ## Step 3: train and register the category classifier
	uv run python -m embedding_service.pipeline.train_classifier

pipeline: data embed train ## Run steps 1 to 3 in order

promote: ## Point the "champion" alias at the candidate version
	uv run python -m embedding_service.pipeline.promote

# Port 5001: macOS uses 5000 for AirPlay Receiver.
MLFLOW_PORT ?= 5001

# The MLflow server rejects requests whose Host header it does not know.
# A container calls it as "host.docker.internal", so that name is allowed.
mlflow-ui: ## Run the MLflow server and UI on http://127.0.0.1:5001
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port $(MLFLOW_PORT) \
		--allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:*"

serve: ## Run the inference service on http://127.0.0.1:8000
	uv run uvicorn embedding_service.service.app:app --host 127.0.0.1 --port 8000

parity: ## Compare vectors of the running service with the batch job's
	uv run python -m embedding_service.parity --url http://127.0.0.1:8000

image: ## Build the container image of the service
	docker build -t embedding-service:dev .

# The container gets the address of the model registry (the MLflow server on
# the laptop) and one CPU and 1 GB of memory, like a small pod. The registry
# records artifacts with their path on the laptop, so mlruns/ is mounted at
# that same path, read-only.
run-image: ## Run the image on http://127.0.0.1:8000 (needs "make mlflow-ui")
	docker run --rm --name embedding-service \
		--cpus 1 --memory 1g \
		-p 127.0.0.1:8000:8000 \
		-e MLFLOW_TRACKING_URI=http://host.docker.internal:$(MLFLOW_PORT) \
		-v "$(CURDIR)/mlruns:$(CURDIR)/mlruns:ro" \
		embedding-service:dev

lint: ## Lint with ruff
	uv run ruff check .

format: ## Format with ruff
	uv run ruff format .

test: ## Run the unit tests
	uv run pytest

check: ## Everything that must pass before a push
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest
