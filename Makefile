.PHONY: help data embed train pipeline promote mlflow-ui serve parity image run-image \
	cluster cluster-registry cluster-load deploy forward cluster-delete \
	lint format test check

help: ## Show the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-17s %s\n", $$1, $$2}'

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
# A container calls it as "host.docker.internal" and a pod in the local
# cluster calls it as "mlflow" (k8s/mlflow-external.yaml), so those names are
# allowed.
#
# The server also stores the artifacts (in mlartifacts/) and hands them out
# over HTTP. A run then records "mlflow-artifacts:/...", an address relative
# to the server, instead of a path on this laptop.
mlflow-ui: ## Run the MLflow server and UI on http://127.0.0.1:5001
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port $(MLFLOW_PORT) \
		--serve-artifacts --artifacts-destination mlartifacts \
		--allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:*,mlflow:*"

serve: ## Run the inference service on http://127.0.0.1:8000
	uv run uvicorn embedding_service.service.app:app --host 127.0.0.1 --port 8000

parity: ## Compare vectors of the running service with the batch job's
	uv run python -m embedding_service.parity --url http://127.0.0.1:8000

# An image is tagged with the commit it was built from, so a tag names one
# content for ever. "-dirty" is added when the working tree has changes that
# are not committed: such an image cannot be traced back to a commit.
IMAGE_TAG ?= $(shell git rev-parse --short HEAD)$(shell test -z "$$(git status --porcelain)" || echo -dirty)
IMAGE ?= embedding-service:$(IMAGE_TAG)

image: ## Build the container image, tagged with the git commit
	docker build -t $(IMAGE) .

# The container gets the address of the model registry (the MLflow server on
# the laptop) and one CPU and 1 GB of memory, like a small pod. It needs no
# mounted folder: the artifacts come from the server over HTTP.
run-image: ## Run the image on http://127.0.0.1:8000 (needs "make mlflow-ui")
	docker run --rm --name embedding-service \
		--cpus 1 --memory 1g \
		-p 127.0.0.1:8000:8000 \
		-e MLFLOW_TRACKING_URI=http://host.docker.internal:$(MLFLOW_PORT) \
		$(IMAGE)

# The local cluster is named, and every command names its kubectl context
# ("kind-" plus the cluster name), so that nothing is ever sent to another
# cluster that kubectl happens to point at.
CLUSTER ?= embedding
KUBECTL = kubectl --context kind-$(CLUSTER)

cluster: ## Create the local Kubernetes cluster (kind, three nodes)
	kind create cluster --name $(CLUSTER) --config k8s/kind-cluster.yaml --wait 120s
	$(KUBECTL) wait --for=condition=Ready nodes --all --timeout=120s
	$(KUBECTL) get nodes
	$(MAKE) cluster-registry

# The registry runs on the laptop. This creates the namespace of the project
# and a Service named "mlflow" in it, so that pods can call the registry by a
# name that belongs to the cluster.
cluster-registry: ## Give the MLflow server on the laptop a name in the cluster
	$(KUBECTL) apply -f k8s/mlflow-external.yaml

# There is no registry yet, so the image is copied into the image store of
# each worker node. Pods never run on the control-plane node.
cluster-load: ## Copy the image to the worker nodes of the local cluster
	kind load docker-image $(IMAGE) --name $(CLUSTER) \
		--nodes $(CLUSTER)-worker,$(CLUSTER)-worker2

# "apply" sends the desired state (k8s/embedding-service.yaml) to the cluster;
# "rollout status" waits until the cluster reports that it has reached it.
deploy: ## Run the inference service in the local cluster
	$(KUBECTL) apply -f k8s/embedding-service.yaml
	$(KUBECTL) -n embedding rollout status deployment/embedding-service --timeout=180s

# The Service has an address inside the cluster only. This opens a tunnel
# from the laptop to it through the API server: good for a look, not a way to
# serve or to load-test.
forward: ## Reach the service in the cluster on http://127.0.0.1:8000
	$(KUBECTL) -n embedding port-forward service/embedding-service 8000:80

cluster-delete: ## Delete the local cluster and everything in it
	kind delete cluster --name $(CLUSTER)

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
