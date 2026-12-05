.PHONY: help data embed train pipeline promote mlflow-ui serve parity lint format test check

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
mlflow-ui: ## Open the MLflow UI on http://127.0.0.1:5001
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

serve: ## Run the inference service on http://127.0.0.1:8000
	uv run uvicorn embedding_service.service.app:app --host 127.0.0.1 --port 8000

parity: ## Compare vectors of the running service with the batch job's
	uv run python -m embedding_service.parity --url http://127.0.0.1:8000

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
