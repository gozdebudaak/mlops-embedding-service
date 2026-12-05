# mlops-embedding-service

A product-similarity embedding service, built end to end as an MLOps exercise:
a batch job embeds a product catalog and trains a small category classifier,
both are versioned in a model registry, and a real-time API serves them on
Kubernetes with autoscaling, monitoring and zero-downtime model rollouts.

Everything runs on CPU. The modelling is deliberately minimal; the focus is on
reproducibility, deployment and operations.

## Architecture

```
Offline (scheduled)                              Online (per request)

product catalog -> batch embedding job -+
                                        +-> model registry -> inference service
                   train classifier ----+    + artifact store   /embed /similar /predict
```

- **Offline:** product text (name + description) is embedded in batch; a simple
  classifier is trained on the embeddings. Each run records its code version,
  data hash, parameters and environment in MLflow.
- **Registry:** versioned models and catalog vectors, with the lineage of each
  version.
- **Online:** a FastAPI service loads a pinned model version at startup and
  answers requests. The query is embedded at request time and compared with
  the precomputed catalog vectors.

## Roadmap

- [x] 1. Batch embedding job, classifier training, MLflow tracking and model registry
- [ ] 2. FastAPI inference service (`/embed`, `/similar`, `/predict`), tests, non-root Docker image
- [ ] 3. Helm chart, HPA, Prometheus metrics, Grafana dashboard, alert rules, load test, model rollout and rollback
- [ ] 4. AWS: EKS, ECR, S3 for model artifacts, IRSA
- [ ] 5. Optional: the same embedding job on Databricks

## Prerequisites

| Tool | Used for | Version used |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Python version, dependencies, lockfile | 0.12 |
| Python | Runtime (managed by uv) | 3.12 |
| Git | Version control | 2.54 |
| make | Short names for the commands below | any |

Later stages also need Docker, a local Kubernetes cluster, kubectl, Helm,
Terraform and the AWS CLI; they are listed here when they are first used.

## Setup

```bash
# Install the pinned Python version (reads .python-version)
uv python install

# Create .venv and install the exact versions from uv.lock
uv sync
```

## Offline pipeline

```bash
make pipeline   # data -> embed -> train
make promote    # release the new model version
make mlflow-ui  # browse runs and the registry on http://127.0.0.1:5001
```

| Step | Command | What it does | Output |
| --- | --- | --- | --- |
| 1 | `make data` | Downloads the pinned dataset, keeps one row per product, takes a seeded sample | `data/products.parquet` + manifest |
| 2 | `make embed` | Embeds name + description of every product | `artifacts/catalog/` (vectors, product rows, manifest), logged to MLflow |
| 3 | `make train` | Trains a logistic regression that predicts the product type from a vector | Registered model version with alias `candidate` |
| 4 | `make promote` | Points the alias `champion` at a version | The version the inference service will load |

The first run downloads the dataset (about 250 MB) and the embedding model
(about 90 MB) from Hugging Face; both are cached. On an Apple M3 Pro the
embedding step handles about 750 products per second on CPU.

### Dataset and model

- **Data:** [Qdrant/hm_ecommerce_products](https://huggingface.co/datasets/Qdrant/hm_ecommerce_products)
  (CC-BY-4.0), a cleaned version of the H&M Personalized Fashion
  Recommendations dataset. Only product name, description and category
  columns are used. The data is not stored in this repository.
- **Embedding model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  (Apache-2.0), 384 dimensions, used as is.

### Reproducibility

A model version is the result of four inputs. Each one is pinned and recorded:

| Input | Pinned by | Recorded in |
| --- | --- | --- |
| Code | Git commit | Run tags and model version tags (`git_commit`, `git_dirty`) |
| Data | Dataset commit in `params.yaml`, SHA-256 of the source file and of the selected rows | `data/products.manifest.json`, run tags, model version tags |
| Parameters | `params.yaml` (embedding model commit, sample size, seeds, classifier settings) | MLflow run parameters |
| Environment | `.python-version`, `uv.lock` | Library versions in the catalog manifest, requirements stored with the model |

Every registered model version carries tags that name the embedding model,
the data hash, the catalog run and the commit that produced it, so the
registry alone answers "what is this version made of".

Release and rollback are alias moves, not rebuilds:

```bash
make promote                                                      # champion -> candidate version
uv run python -m embedding_service.pipeline.promote --version 1   # roll back to version 1
```

## Inference service

Work in progress (stage 2). At startup the service loads the embedding model,
the classifier version that the `champion` alias points to and the catalog
vectors that classifier was trained on, then answers requests from memory. It needs the local MLflow registry (`mlflow.db`,
`mlruns/`), so run `make pipeline` and `make promote` first.

```bash
make serve   # http://127.0.0.1:8000, interactive API docs on /docs
```

```bash
curl -s -X POST http://127.0.0.1:8000/embed \
  -H 'Content-Type: application/json' \
  -d '{"name": "Strap top", "description": "Jersey top with narrow straps."}'
```

| Endpoint | What it does |
| --- | --- |
| `GET /healthz` | Liveness: the process is responsive. Never touches the models |
| `GET /readyz` | Readiness: startup has finished and requests can be served; HTTP 503 otherwise |
| `GET /info` | What this process loaded at startup: classifier version and its lineage, catalog, embedding model commit, text template version, CPU settings |
| `POST /embed` | Returns the 384-dimensional vector of one product text, with the model commit and text template that produced it |
| `POST /predict` | Suggests a product category with its probability, two alternatives and the classifier version that answered |
| `POST /similar` | Returns the catalog products most similar to one product text (`limit` 1 to 50, default 5) with their cosine similarity |

Measured on an Apple M3 Pro, one client sending requests one at a time:

| | Value |
| --- | --- |
| Process start until ready | about 5 s: library imports, then embedding model 0.7 s (local cache), classifier 0.9 s, catalog 0.1 s, warm-up 0.1 s |
| `/embed`, `/predict` | median 4.5 ms, p95 5.7 ms |
| `/similar` | median 6.1 ms, p95 7.6 ms |
| Memory of the process | 634 MB, of which 31 MB are the catalog vectors |

### Health and readiness

Startup runs in this order: load the embedding model, load the classifier,
load the catalog, check that all three match, run one warm-up request through
all of them. Only then does the process open its port, so until that moment
both endpoints refuse the connection.

| Endpoint | Question it answers | Intended Kubernetes probe |
| --- | --- | --- |
| `/healthz` | Is the process responsive? | Liveness: a failure restarts the container |
| `/readyz` | Can it answer correctly now? | Startup and readiness: a failure keeps traffic away |

`/healthz` does not run a model on purpose. A liveness check that depends on
inference fails when the service is busiest and restarts pods under load.

The warm-up request moves the one-time cost of the first inference into
startup. Over three starts each, the first real request took 19 to 108 ms
without it and 14 to 16 ms with it; the following requests take 5.5 ms.

| Status | When |
| --- | --- |
| 200 | Answered |
| 422 | Invalid input: empty or too long text, `limit` out of range, body is not JSON |
| 503 | `/readyz` before startup has finished or after shutdown has begun |
| connection refused | The process is still starting or has stopped |

### Concurrency and capacity

Inference is CPU work, so one process has a throughput ceiling. Past it,
requests wait in a queue and latency grows with the number of waiting clients.
Measured on an Apple M3 Pro (12 cores) with `/similar`, load generator on the
same machine:

| Requests in the models at once (one process) | Throughput | CPU used | CPU per request |
| --- | --- | --- | --- |
| 1 | 176 req/s | 1.0 cores | 5.7 ms |
| 2 | 200 req/s | 1.7 cores | 8.4 ms |
| 4 | 239 req/s | 2.4 cores | 10.2 ms |
| 40 (framework default) | 224 req/s | 3.0 cores | 13.3 ms |

The first core gives 176 req/s; two more cores add about 50. More threads per
model call did not help either (same throughput with 1, 2 or 6). Capacity
comes from more processes, each with its own copy of the models:

| Worker processes | Throughput (16 clients) | Memory |
| --- | --- | --- |
| 1 | 220 req/s | 710 MB |
| 2 | 349 req/s | 1.4 GB |
| 4 | 499 req/s | 2.4 GB |

So the service runs one model call at a time on one thread per process, and
scales by adding pods. Both values can be changed without a rebuild:

| Setting | Default | Meaning |
| --- | --- | --- |
| `INFERENCE_THREADS` | 1 | CPU threads one model call may use |
| `INFERENCE_CONCURRENCY` | 1 | Requests that may run in the models at the same time; the others wait |

`/healthz`, `/readyz` and `/info` do not wait in that queue. With 64 clients
keeping the service busy, `/healthz` answered in 1 ms; when it shared the
queue it took 330 ms.

### Which model version is running

The alias is resolved to a version number once, at startup. The loaded model
stays in memory until the process restarts, so moving `champion` does not
change a running service. `GET /info` reports what the process actually
loaded; the registry only says what a new process would load.

A classifier only works on the vectors it was trained on. At startup the
service compares the lineage tags of the classifier (embedding model name and
commit, text template version) with its own settings and refuses to start on
a mismatch. The catalog manifest goes through the same check.

### Similarity search

The classifier version names the batch run it was trained on (`catalog_run_id`).
The service downloads the catalog of that run from the MLflow artifact store,
verifies the SHA-256 of the vectors against the manifest and keeps them in
memory, so classifier and catalog are always released as one unit.

`/similar` embeds the query and scores it against every catalog vector (a dot
product, which is the cosine similarity for unit-length vectors). The search
is exact. Time and memory grow linearly with the catalog:

| Products | Vectors in memory | Search time |
| --- | --- | --- |
| 20,000 (this catalog) | 31 MB | 1.3 ms |
| 200,000 | 307 MB | 15 ms |
| 1,000,000 | 1.5 GB | 88 ms |

Past a few hundred thousand products per replica, an approximate nearest
neighbour index or a vector database is the usual next step.

### Parity with the batch job

Query vectors are compared with catalog vectors, so both must be built the
same way. Three things keep them aligned:

1. **Shared code.** The service and the batch job build the model input with
   the same functions (`text.py`, `embedder.py`).
2. **Recorded versions.** The catalog manifest and every `/embed` response name
   the embedding model commit and the text template version.
3. **A measured check.** `make parity` sends 50 catalog products to the running
   service and compares the answers with the stored catalog vectors. It exits
   with status 1 if any cosine similarity is below 0.9999.

```bash
make serve    # terminal 1
make parity   # terminal 2
```

A mismatch does not raise an error by itself: the service keeps answering
HTTP 200. With only the separator of the text template changed, 15% of the
top-5 similar products and 3% of the predicted categories were different.

## Project layout

```
params.yaml                    All pipeline parameters
src/embedding_service/
  config.py                    Typed access to params.yaml, local paths
  text.py                      Text preprocessing shared by batch job and service
  embedder.py                  Loads and calls the embedding model (batch job and service)
  lineage.py                   Hashes, git state, library versions
  parity.py                    Compares vectors of a running service with the catalog
  tracking.py                  MLflow connection settings, alias names
  pipeline/
    prepare_data.py            Step 1
    embed_catalog.py           Step 2
    train_classifier.py        Step 3
    promote.py                 Step 4
  service/
    app.py                     FastAPI application: startup, endpoints
    catalog.py                 Catalog vectors in memory, similarity search
    registry.py                Loads the released classifier, checks it matches the service
    schemas.py                 Request and response bodies
tests/                         Unit tests (no network, no model download)
```

## Checks

Lint, format and tests must pass before every push.

```bash
make check
```
