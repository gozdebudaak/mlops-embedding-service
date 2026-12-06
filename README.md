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
- [x] 2. FastAPI inference service (`/embed`, `/similar`, `/predict`), tests, non-root Docker image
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
| Docker | Building and running the container image | 29.8 |
| [kind](https://kind.sigs.k8s.io/) | Local Kubernetes cluster (`brew install kind`) | 0.33 |
| kubectl | Talking to the cluster (comes with Docker Desktop) | 1.36 |
| [Helm](https://helm.sh/) | Installing the service into the cluster (`brew install helm`) | 4.3 |

Later stages also need Terraform and the AWS CLI; they are listed here when
they are first used.

## Setup

```bash
# Install the pinned Python version (reads .python-version)
uv python install

# Create .venv and install the exact versions from uv.lock
uv sync
```

## Offline pipeline

```bash
make mlflow-ui  # terminal 1: the MLflow server, http://127.0.0.1:5001
make pipeline   # terminal 2: data -> embed -> train
make promote    # release the new model version
```

The pipeline and the service talk to the MLflow server and never open its
files directly, so the server has to be running. It keeps the run records in
`mlflow.db` and the artifacts in `mlartifacts/`; see
[Artifacts over the network](#artifacts-over-the-network).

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
vectors that classifier was trained on, then answers requests from memory. It needs the MLflow server
(`make mlflow-ui`) and a released model version, so run `make pipeline` and
`make promote` first.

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
| `INFERENCE_THREADS` | 1 | CPU threads one request may use, in torch, numpy and scikit-learn (see [Running the container](#running-the-container)) |
| `INFERENCE_CONCURRENCY` | 1 | Requests that may run in the models at the same time; the others wait |

`/healthz`, `/readyz` and `/info` do not wait in that queue. With 64 clients
keeping the service busy, `/healthz` answered in 1 ms; when it shared the
queue it took 330 ms.

### Which model version is running

The alias is resolved to a version number once, at startup. The loaded model
stays in memory until the process restarts, so moving `champion` does not
change a running service. `GET /info` reports what the process actually
loaded; the registry only says what a new process would load.

When `MODEL_VERSION` is set, the service loads that version number and does
not read the alias at all (`/info` then shows `loaded_from_alias: null`). The
Helm chart always sets it: see "Releasing a model version" below.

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

### Runtime dependencies

The container image installs only what the service needs to answer requests.
`pyproject.toml` separates three lists:

| List | Contents | Installed by |
| --- | --- | --- |
| `dependencies` | What the service imports at run time | `uv sync --no-default-groups` (the image) |
| `pipeline` group | Dataset download, full MLflow (tracking server, UI, SQLite store) | `uv sync` |
| `dev` group | pytest, ruff, httpx | `uv sync` |

A plain `uv sync` still installs all three, so local work is unchanged.

On Linux the `torch` wheel on PyPI is built for NVIDIA GPUs and depends on the
CUDA libraries. The service runs on CPU, so on Linux `torch` comes from the
CPU-only PyTorch index (`[tool.uv.sources]`). Download size of the wheels a
Linux x86_64 install needs, from `uv.lock`:

| Install | Packages | Wheels |
| --- | --- | --- |
| Before: one list, `torch` from PyPI | 134 | 3226 MB |
| CPU-only `torch`, service and pipeline | 115 | 446 MB |
| CPU-only `torch`, service only (the image) | 84 | 397 MB |

These are download sizes, not the size of the image (see
[Container image](#container-image)). The service-only list also leaves out packages the service
never calls, among them Flask, gunicorn, SQLAlchemy, matplotlib and the Docker
client.

Two things to know when changing these lists:

- `[tool.uv.sources]` applies only to direct dependencies. `torch` is used
  through `sentence-transformers`, but it is listed in `dependencies` so that
  the CPU-only source applies to it.
- MLflow saved the classifier in the `skops` format. The full `mlflow` package
  installs `skops`; `mlflow-skinny` does not, so it is listed explicitly.
  Without it the service fails at startup with `No module named 'skops'`.

The service-only install was checked by starting the service from it against
an MLflow server (`MLFLOW_TRACKING_URI=http://127.0.0.1:5001`) and running
`make parity`. It has no SQLite driver for MLflow, so it cannot read
`mlflow.db` directly.

## Container image

```bash
make image    # docker build -t embedding-service:<git commit> .
```

The tag is the short hash of the commit the image was built from
(`embedding-service:32ff1f4`). When the working tree has uncommitted changes,
`-dirty-` and a hash of those changes are added
(`embedding-service:32ff1f4-dirty-c2d0c2a`), so that two different sets of
changes never share a tag. A tag then names one content and is never reused;
see [Image tags](#image-tags).

The image holds Python, the run-time dependencies, the embedding model and the
service code. It is built in two stages: the build stage has `uv` and does the
downloads, the runtime stage receives only the results.

The runtime stage has one layer per thing that changes at its own pace:

| Layer | Changes when | Size |
| --- | --- | --- |
| Base image (`python:3.12.16-slim-trixie`) | The base image is updated | 160 MB |
| Dependencies (`/app/.venv`) | `uv.lock` changes | 1.72 GB |
| Embedding model (`/opt/huggingface`) | `params.yaml` changes | 92 MB |
| Service code (`/app/embedding_service`) | Most commits | 90 kB |

Measured on the laptop, image built for `linux/arm64`:

| | |
| --- | --- |
| Image size, unpacked | 1.97 GB |
| Image size, compressed (`docker save`, close to what a node pulls) | 591 MB |
| Full build | 109 s the first time, 66 s with the downloads cached |
| Rebuild after a code change | 16 s, 9 of 10 layers unchanged |
| Import the service and load the model, no network | 3.8 to 6.0 s |

`docker image ls` reports 2.56 GB for this image: Docker Desktop counts the
compressed and the unpacked copy together.

Decisions in the `Dockerfile`, each one checked on the built image:

- **The embedding model is in the image.** It is downloaded at build time, and
  the container runs with `HF_HUB_OFFLINE=1`. Checked by loading the model and
  encoding a text in a container started with `--network none`. The build
  itself runs the same load as a self-test and fails if it does not work.
- **The classifier and the catalog are not in the image.** They change with
  every pipeline run and are loaded from the model registry at startup.
- **The container does not run as root.** It runs as user 10001, which cannot
  write to `/app` or to the model folder; only `/tmp` is writable. The image
  has no `uv`, compiler or `curl`.
- **The dependencies are a layer of their own.** The project is not installed
  into the environment; the code is copied next to it. In a first version the
  code was installed into the environment, and every code change produced a
  new 1.45 GB layer (51 s to rebuild, and the whole layer to push and pull).
- **Bytecode is compiled at build time.** The user of the container cannot
  write `.pyc` files, so without this every start compiles every module again:
  about 9 s instead of about 4 s to import the service and load the model.

The image above is built for the CPU architecture of the machine that builds
it (`arm64` on an Apple Silicon laptop). A cluster with `x86_64` nodes needs
`docker build --platform linux/amd64`.

### Running the container

```bash
make mlflow-ui    # terminal 1: the MLflow server, which is the model registry
make run-image    # terminal 2: the service in a container, 1 CPU and 1 GB
make parity       # terminal 3: compare its vectors with the batch job's
```

The container needs two things from outside:

| Need | How it gets it locally | In a cluster (later stages) |
| --- | --- | --- |
| The address of the registry | `MLFLOW_TRACKING_URI=http://host.docker.internal:5001` | The address of the MLflow service |
| The artifacts the registry points to | At first: `mlruns/` mounted read-only at the same path as on the laptop. Since stage 3: from the MLflow server over HTTP, no mount | Object storage (S3) |

Both were found by starting the container and reading the error:

1. The MLflow server answered `403 Invalid Host header`. It only accepts
   requests addressed to names it knows; `make mlflow-ui` now allows
   `host.docker.internal`.
2. Then the registry answered, but loading the classifier failed with
   `No such artifact`. The registry stores where an artifact is, and for a
   local run that is a path on the laptop, which does not exist in the
   container.

Measured with `--cpus 1 --memory 1g` on the laptop (`/similar`):

| | |
| --- | --- |
| Container start to ready | 5.6 s |
| Memory | 525 to 534 MiB |
| 1 client | 86 req/s, p50 11 ms |
| 16 clients | 102 req/s, p50 150 ms |
| 64 clients | 101 req/s, p50 615 ms, no failed requests |
| `/healthz` with 64 clients | 2 to 3 ms |
| `make parity` | pass, minimum cosine 1.000000 |
| `docker stop` | 1.4 s, exit code 0 |

The parity check matters here: the batch job ran with the macOS build of
torch and the container runs the Linux CPU-only build.

**Thread pools and the CPU limit.** The first container with a limit of 1 CPU
answered 7 requests per second instead of about 90. torch, numpy, scipy and
scikit-learn bring five thread pools between them (OpenMP and OpenBLAS), and
each pool had 12 threads, one per core of the machine: the libraries see the
cores of the node, not the CPU limit of the container. 57 threads shared one
CPU, and the kernel paused the container in 97% of its scheduling periods.

| Container with `--cpus 1` | Threads | Throughput (1 client) | Periods throttled |
| --- | --- | --- | --- |
| `INFERENCE_THREADS` limits torch only | 57 | 7 req/s | 97% |
| All pools limited | 7 | 86 req/s | 6 to 11% |

`INFERENCE_THREADS` is therefore passed on as `OMP_NUM_THREADS`, which all of
these libraries read, before any of them is imported
(`service/__init__.py`). It has to be done at that moment: once a library is
loaded, its OpenMP limit can only be changed for the calling thread, and
requests run in other threads. Setting it from inside the running service
reached only 57 req/s.

A container on this laptop is slower than the same code run directly (86
against 160 to 200 req/s for one client). The cause was not investigated; the
capacity of a pod is measured on the cluster in stage 3.

With `--read-only` the container fails at startup, because loading the catalog
needs a temporary folder; with `--read-only --tmpfs /tmp` it works.

## Local Kubernetes cluster

Stage 3 runs the image on Kubernetes. The cluster is local and made with
[kind](https://kind.sigs.k8s.io/), which runs every node as a Docker
container.

```bash
make cluster          # create the cluster described in k8s/kind-cluster.yaml
make cluster-delete   # delete it and everything in it
```

| Decision | Why |
| --- | --- |
| The cluster is a file (`k8s/kind-cluster.yaml`) | It can be deleted and rebuilt with one command, and everyone gets the same cluster. |
| A cluster of its own, not the one built into Docker Desktop | That cluster is shared with other projects. Operators and cluster-wide resources installed for this project stay out of it. |
| One control-plane node, two workers | The shape of a managed cluster such as EKS. Pods run on the workers only, so spreading pods over nodes and draining a node can be tried. |
| Every command names its context (`kind-embedding`) | A command can never go to another cluster that kubectl happens to point at. |
| The node image is pinned by digest | The Kubernetes version (1.37.0) stays the same when kind is upgraded. |

Measured on the laptop (kind 0.33.0, containerd 2.3.4 on the nodes):

| What | Result |
| --- | --- |
| `make cluster`, node image already downloaded | 34 to 36 s until all three nodes are Ready |
| `make cluster` the first time (downloads the node image) | about 2 minutes |
| Memory of an idle cluster | control plane 750 to 920 MiB, each worker 160 to 200 MiB, about 1.1 GB in total |

`kind create cluster --wait` waits for the control plane only; the workers are
`NotReady` for a few more seconds. `make cluster` therefore waits until every
node is Ready.

`kind create cluster` makes `kind-embedding` the current kubectl context.
To go back to another cluster: `kubectl config use-context <name>`.

An image built on the laptop is not in the cluster. Each node has its own
container runtime (containerd) and its own image store, and a pod can only
start from an image that is on its node or that the node can pull from a
registry. A pod started from an image that is only on the laptop stays in
`ImagePullBackOff`: the node reads the name `embedding-service:<tag>` as
`docker.io/library/embedding-service:<tag>`, and that repository does not
exist.

There is no registry yet, so the image is copied to the worker nodes:

```bash
make image          # build, tagged with the git commit
make cluster-load   # copy that image to both worker nodes
```

| What | Result |
| --- | --- |
| Loading the image to one node, first time | 20 to 21 s |
| Loading a new tag when the node already has the layers | 14 s for both workers |

A deleted and rebuilt cluster has empty nodes: the image has to be loaded
again.

### Image tags

A tag is a name that can be moved to other content; a digest is the hash of
the content and cannot. Kubernetes compares names: with the default pull
policy (`IfNotPresent`) a node that already has an image under a name never
looks for a newer one.

Tried on the cluster with one tag (`embedding-service:demo`) built twice and
loaded to one worker each:

| Pod on | Image in the pod spec | Digest the pod runs |
| --- | --- | --- |
| `embedding-worker` | `embedding-service:demo` | `sha256:4791a686...` |
| `embedding-worker2` | `embedding-service:demo` | `sha256:22aaf22c...` |

Two pods of the "same" image ran different content, and nothing in Kubernetes
showed it except the digest. With a reused tag a rollout does not start either
(the pod spec has not changed), and there is nothing to roll back to. So every
build gets its own tag, the commit hash, and a tag is never built twice from
different content.

| Pull policy | Behaviour | Here |
| --- | --- | --- |
| `IfNotPresent` (default for every tag except `latest`) | Use the image on the node; pull only if it is missing | Works with a loaded image |
| `Always` (default for `latest` and for no tag) | Ask the registry at every pod start | `ImagePullBackOff`, even with the image on the node: there is no registry |

The image holds the code, the dependencies and the embedding model, so its tag
versions all three. The classifier is versioned separately, in the model
registry.

### Reaching the model registry from a pod

The registry is the MLflow server on the laptop, outside the cluster. Pods
call it by a name that belongs to the cluster, `http://mlflow:5001`:

```bash
make cluster-registry   # namespace "embedding" and the Service "mlflow"
```

`make cluster` runs this too. The Service
([k8s/mlflow-external.yaml](k8s/mlflow-external.yaml)) has the type
`ExternalName`: the cluster DNS answers the name `mlflow` with
`host.docker.internal`, the name Docker Desktop gives the laptop. If the
registry moves, only that file changes; the pods keep calling `mlflow`.

| Tried from a pod in the namespace `embedding` | Result |
| --- | --- |
| Resolve `host.docker.internal` | `192.168.65.254` |
| Resolve `mlflow` and `mlflow.embedding.svc.cluster.local` | the same address |
| Service without `MLFLOW_TRACKING_URI` | exit code 3: no registry address |
| `MLFLOW_TRACKING_URI=http://mlflow:5001`, server does not allow the host name `mlflow` | exit code 3: `403 Invalid Host header` |
| The same, server started with `mlflow:*` in `--allowed-hosts` | the registry answers; startup then fails with `No such artifact` |

The last row is as far as a pod got with artifacts recorded as a path on the
laptop: a pod has no such path. `docker run` hid this with a mount of
`mlruns/`.

The MLflow server has to be started with `make mlflow-ui` from this version
on, so that it accepts the host name `mlflow`.

### Artifacts over the network

A run records where its artifacts are, and that address is fixed when the
run is written. The first runs of this project recorded a path on the laptop
(`/Users/.../mlruns/1/...`), because the pipeline wrote the files itself.
Such an address means nothing on another machine.

Now the pipeline and the service only talk to the MLflow server
(`DEFAULT_TRACKING_URI` in `tracking.py`). The server stores the artifacts
and hands them out over HTTP, and a run records an address relative to the
server:

| Model version | Recorded artifact address | Loadable from a pod |
| --- | --- | --- |
| 1 and 2 | `/Users/.../mlruns/1/models/m-.../artifacts` | no |
| 3 | `mlflow-artifacts:/2/models/m-.../artifacts` | yes |

A pod that knows `http://mlflow:5001` therefore needs nothing else: no
mounted folder, no credentials for a storage system. Tried on a copy of the
registry: the pod loaded classifier version 3 and its catalog (31 MB) and was
ready; `make run-image` works without the `mlruns/` mount.

The trade-off: every artifact download goes through the MLflow server, so the
server has to be up when a pod starts. The alternative is object storage (S3)
that pods read directly, which needs credentials in every pod; that is
stage 4.

**If the pipeline was run before this change.** The address of an
experiment's artifacts cannot be changed afterwards, so the old experiment is
renamed and the pipeline creates a new one through the server:

```bash
make mlflow-ui    # restart the server, it now stores the artifacts
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 uv run mlflow experiments rename --experiment-id 1 --new-name product-embeddings-local-artifacts
make pipeline     # registers a new model version
make promote
```

### Deployment and Service

```bash
make deploy     # install or upgrade the Helm release, wait for the rollout
make forward    # tunnel from http://127.0.0.1:8000 to the Service (for a look)
```

The chart (see [Helm chart](#helm-chart)) holds two objects:

| Object | What it is for |
|---|---|
| Deployment | "Two copies of this pod template." It creates a ReplicaSet, which keeps that number of pods alive. A change of the template is a rollout |
| Service (`ClusterIP`) | One address that stays (`embedding-service`, port 80) for pods whose addresses change. Connections are spread over the pods that carry the label of its selector |

Nothing names a pod. Deployment, ReplicaSet and Service find their pods by the
label `app.kubernetes.io/name: embedding-service`.

Measured with a client pod that sends `/predict` to the Service every 0.1 s,
with a new connection per request:

| Event | Result |
|---|---|
| Two pods that are up | 85 of 85 requests answered |
| A pod is deleted | The replacement pod exists in the same second |
| A pod is deleted, client keeps calling | 38 of 262 requests failed (`Connection refused`), for about 7 s |
| Scaled from 2 to 3 pods | 26 of 255 requests failed (`Connection refused`), for about 7 s |
| Scaled from 3 to 2 pods | 0 of 168 requests failed (one run) |

The failures have one cause. The Deployment reported `2/2` ready and "rolled
out" one second after it was created, and a new pod was put behind the Service
at the age of one second, while the service needs about 8 s to load its model
before it listens. Without a readiness probe Kubernetes takes "the process is
running" for "the pod can take requests". More pods made the service less
available for those seconds, which is the opposite of what scaling out is for.

### Probes

The container answers three questions of the kubelet:

| Probe | Question | Asks | If the answer is no |
|---|---|---|---|
| Startup | Have you finished starting? | `/readyz` every 2 s, up to 30 times (60 s; a start takes about 8 s) | The other probes wait. After 60 s the container is restarted |
| Readiness | Can you take requests now? | `/readyz` every 5 s, 2 failures | The pod is taken out of the Service. No restart |
| Liveness | Can the process still answer at all? | `/healthz` every 10 s, 3 failures | The container is restarted |

The liveness probe asks `/healthz`, which checks nothing outside the process.
A restart cannot repair a registry that is down; a liveness probe that
depends on it would restart every pod at the same time.

Measured with the same client as above:

| Event | Without probes | With probes |
|---|---|---|
| `rollout status` reports success | after 1 s, before any pod listens | after 20 s, both pods serving |
| Scaled from 2 to 3 pods | 26 of 255 requests failed | 0 of 252 failed; the new pod showed `0/1` for about 8 s and was not behind the Service |
| A pod that cannot reach the registry | `Running 1/1` for 4 min 16 s with its port closed | `0/1` from the start; killed after 60 s ("failed startup probe") and restarted |
| The process of one pod is frozen (`SIGSTOP`) | not measured; nothing would notice | out of the Service after 8 to 12 s (4 requests timed out before that); restarted after 66 s; ready again after 72 s |
| Scaled from 3 to 2 pods | 0 of 168 failed | 0 of 305 failed (three runs) |
| Rolling update | not measured | 5 of 421 and 6 of 381 requests failed (`Connection refused`) |

Still open: the failures during a rolling update. They come at the two moments
at which an old pod is stopped, not when a new one starts. Probes cover the
start of a pod; its stop is a subject of its own (rollout, later in this
stage).

The restart of the frozen pod took 66 s: 30 s until the third liveness failure,
then the default grace period of 30 s, because a frozen process cannot react
to `SIGTERM`.

### Resources

| | Request | Limit | Why |
|---|---|---|---|
| CPU | 1 | 1 | The service runs one model call at a time on one thread (see [Concurrency and capacity](#concurrency-and-capacity)) |
| Memory | 1Gi | 1Gi | The process holds about 490 MiB; see the measurements below |

A request is what the scheduler reserves on a node; a pod that asks for more
than any node has left stays `Pending` (tried with a request of 13 CPUs on
nodes of 12: `0/3 nodes are available: ... 2 Insufficient cpu`). A limit is
what the kernel enforces. Requests equal limits, so the pod is in the QoS
class `Guaranteed` and is the last to be evicted when a node runs short of
memory. Without any requests it was `BestEffort`, the first.

The memory limit was chosen by running the service with different limits and
calling it one request at a time from another pod:

| Memory limit | Result | `/predict`, short text (median) | `/similar`, long text (median) |
|---|---|---|---|
| 440Mi, 480Mi | `OOMKilled` (exit code 137) at startup, then `CrashLoopBackOff` | | |
| 520Mi | Starts, `1/1`, 0 restarts, hit its limit 490 times | 9751 ms | 12101 ms |
| 640Mi | Starts, hit its limit 193 times | 9 ms (p95 75 ms) | 247 ms |
| 768Mi | Never at its limit | 9 ms (p95 15 ms) | 84 ms |
| 1024Mi | Never at its limit | 8 ms (p95 15 ms) | 86 ms |
| none | | 9 ms (p95 13 ms) | 87 ms |

A memory limit that is too low does not only show as `OOMKilled`. Just above
the size of the process the pod is not killed: the kernel keeps taking away
the cached pages of the files the process runs from (the Python libraries)
and reads them again from disk. The pod stays "ready", is never restarted,
and is a thousand times slower. 768Mi is the lowest limit without that
pressure; 1Gi leaves about 30% above it.

The CPU limit cost nothing in this measurement (one request at a time): 4 to 5
of about 450 periods were throttled, 3 ms in total, and the latency equals
that of a pod without limits. Whether that holds with clients waiting in the
queue is for the load test.

Local cluster only: each kind node reports the CPUs and memory of the whole
Docker VM (12 CPUs, 7.9 GiB), so three nodes promise three times what exists.
The scheduler works on those numbers; they say nothing about what fits on the
laptop.

### Security context

What the process may do if someone gets to run code in it (a vulnerable
library, a poisoned model file). Read inside a running pod, before and after:

| | Before | After | Setting |
|---|---|---|---|
| User | 10001, because the image says so | 10001, and the cluster refuses anything else | `runAsNonRoot`, `runAsUser` |
| Capabilities it could gain (`CapBnd`) | `00000000a80425fb` | `0000000000000000` | `capabilities.drop: ["ALL"]` |
| May gain rights through a setuid program (`NoNewPrivs`) | yes (0) | no (1) | `allowPrivilegeEscalation: false` |
| System call filter (`Seccomp`) | none (0) | the runtime's default filter (2) | `seccompProfile: RuntimeDefault` |
| Root filesystem | mounted read-write | mounted read-only | `readOnlyRootFilesystem: true` |
| Token for the Kubernetes API | mounted in the pod | not there | `automountServiceAccountToken: false` |

With a read-only root filesystem and nothing else the service did not start:
`No usable temporary directory found in ['/tmp', ...]` (MLflow downloads the
classifier and the catalog into a temporary folder). `/tmp` is therefore an
`emptyDir` volume with a size limit, the one place the process can write to.
Latency is unchanged (`/predict` 9 ms, `/similar` 78 ms, medians).

The namespace enforces this for every pod, through the label
`pod-security.kubernetes.io/enforce: restricted` (Pod Security Admission):

| Tried | Result |
|---|---|
| `kubectl run` of a pod without a security context | Refused by the API server: `violates PodSecurity "restricted:latest"`, with the list of missing settings |
| A Deployment without a security context | Accepted with a warning; its ReplicaSet cannot create a pod (`FailedCreate`), the Deployment stays at `0/1` |
| The Deployment of this repository | Rolled out |

A Deployment that breaks the rule is not refused itself: only its pods are.
It shows as a Deployment that never becomes ready, and the reason is in the
events of the ReplicaSet.

### Helm chart

The Deployment and the Service are templates in `charts/embedding-service/`.
A release is the chart rendered with a set of values and installed under a
name; every change of it is a numbered revision that Helm stores in the
namespace (a Secret per revision).

```bash
make image cluster-load deploy                # build, copy to the nodes, release
make deploy IMAGE_TAG=32ff1f4                 # release the image of one commit
make deploy MODEL_VERSION=4                   # release one version of the classifier
helm template embedding-service charts/embedding-service \
  --set image.tag=32ff1f4 --set-string model.version=3   # only render
helm --kube-context kind-embedding -n embedding history embedding-service
```

A setting is a value when it differs between environments or between
releases; what belongs to the service itself (probes, security context) is
fixed in the templates.

| Value | Default | Why it is a value |
|---|---|---|
| `image.tag` | none, required | Changes with every release. Rendering without it fails: `image.tag is required` |
| `model.version` | none, required | The version number of the registered classifier. `make deploy` asks the registry which version `champion` points to and passes the number |
| `image.repository` | `embedding-service` | A bare name locally, the ECR address on AWS |
| `replicaCount` | 2 | Differs by environment |
| `mlflow.trackingUri` | `http://mlflow:5001` | Where the registry is differs by environment |
| `resources` | 1 CPU, 1Gi | A node type with another CPU may need other numbers |
| `service.port` | 80 | |
| `metrics.serviceMonitor.enabled` | `false` | The object needs the Prometheus Operator in the cluster. `make deploy` sets it to `true` when the cluster knows the kind |
| `metrics.prometheusRule.enabled` | `false` | The alert rules; the same reason and the same switch |

Tried in the local cluster:

| Tried | Result |
|---|---|
| Install over the objects that `kubectl apply` had created | Refused: `exists and cannot be imported into the current release: invalid ownership metadata`. The old Deployment and Service were deleted first (a short outage, acceptable locally) |
| Render against the old Deployment | `spec.selector ... field is immutable`: the chart's selector has one more label (`app.kubernetes.io/instance`), and the selector of a Deployment cannot be changed |
| First install with `--wait` | 11 s, two pods ready |
| `helm upgrade --set replicaCount=3`, then a plain `make deploy` | 3 pods, then 2 again: a value given on one command line is not remembered by the next upgrade |
| Upgrade to an image tag that does not exist, `--wait --timeout 40s` | Failed after 41 s. The two old pods kept serving; one new pod stayed in `ErrImagePull` and the release in status `failed` |
| The same with `--rollback-on-failure` | Failed after 40 s, then rolled back by Helm (`Rollback to 3`): no leftover pod, the Deployment names the old image again |
| `kubectl scale --replicas=4`, then a `helm upgrade` | The upgrade failed: `conflict with "kubectl" with subresource "scale" ... .spec.replicas`. Helm 4 applies on the server side, where every field has an owner, and `kubectl scale` had taken the field. `--force-conflicts` takes it back. The number of pods is changed in the values, not by hand |

`make deploy` therefore uses `--wait` and `--rollback-on-failure`: a deploy
either ends with ready pods or leaves the release as it was.

`k8s/mlflow-external.yaml` is not part of the chart. It describes the local
environment (the namespace and the name of the registry on the laptop), not
the service.

### Releasing a model version

A pod does not ask the registry "which version is `champion`?". The deploy
asks, once, and gives every pod the number (`MODEL_VERSION`, from the value
`model.version`).

| With the alias read by every pod | With the number in the release |
|---|---|
| Moving `champion` changes nothing until a pod restarts, and then only that pod: two versions answer side by side and nothing records it | A new version changes the pod template, so it is a rollout: one pod at a time, each one ready before the next |
| Going back means moving the alias and restarting pods by hand | `helm rollback` returns to the revision before, model version included |
| `helm history` shows nothing about models | Every model release is a revision; `kubectl get pods -L model-version` shows what each pod serves |

`make promote` still decides which version is released next: `make deploy`
reads the alias. `make deploy MODEL_VERSION=4` releases a version whatever the
alias says, for example a candidate in a test cluster.

Measured in the local cluster, with one client sending 10 requests per second
through the Service:

| Tried | Result |
|---|---|
| `make deploy MODEL_VERSION=4` (version 3 was running) | 20 s. 6 of 420 requests failed (`Connection refused`). Version 3 answered until second 24, version 4 from second 14: for 10 s both did |
| `helm rollback embedding-service --wait` | 17 s. 4 of 427 requests failed |
| `make deploy MODEL_VERSION=99` (no such version) | The new pod exited at startup and was restarted; after the timeout Helm rolled the release back. 0 of 471 requests failed: the old pods are only removed when a new one is ready |

The failed requests at the moment an old pod is removed are not solved yet;
that is the subject of the zero-downtime step. The registry is still needed
when a pod starts, also with a pinned number.

### Metrics

The service keeps counters in memory and shows them as text on `GET /metrics`,
in the Prometheus format. It sends nothing anywhere: Prometheus fetches the
page.

| Metric | Type | Labels | Answers |
|---|---|---|---|
| `embedding_service_requests_total` | counter | `route`, `status` | How many requests per second, and what share fails |
| `embedding_service_request_duration_seconds` | histogram | `route` | How long a request takes (percentiles), from arrival to answer, waiting included |
| `embedding_service_requests_in_progress` | gauge | | How many requests are in the process right now; above 1 means a queue |
| `embedding_service_model_info` | gauge, always 1 | `classifier_version`, `embedding_model_revision`, `catalog_run_id` | Which models this pod loaded |

| Decision | Why |
|---|---|
| `route` is the route of the application (`/predict`), not the path of the request | Every label value is a time series. All unknown paths share the value `unmatched`: 113 different wrong paths made one series |
| The label is not called `endpoint` | Prometheus in Kubernetes labels every target with `namespace`, `service`, `pod`, `container`, `endpoint`, `job` and `instance`. With a label of the same name the metric loses: its own label was renamed to `exported_endpoint`, and `sum by (endpoint)` showed one line, `http` |
| `/healthz`, `/readyz` and `/metrics` are not counted | Probes and scrapes arrive every few seconds without any user; they would hide the real traffic |
| Buckets from 5 ms to 10 s | A histogram counts requests per bucket and percentiles are estimated from the counts, so the bounds are dense where the service normally answers (10 to 100 ms) |
| A registry per application object | Tests build several applications in one process |

### Prometheus

```bash
make monitoring       # Prometheus Operator, Prometheus, kube-state-metrics and Grafana, namespace "monitoring"
make deploy           # the release now includes a ServiceMonitor
make prometheus       # http://127.0.0.1:9090
make grafana          # http://127.0.0.1:3000
helm --kube-context kind-embedding -n monitoring uninstall monitoring   # remove it again
```

`make monitoring` installs the community chart `kube-prometheus-stack`, pinned
to version 94.5.0, with the values in `k8s/monitoring-values.yaml`. The chart
is a whole monitoring platform; Alertmanager, the node exporter, the
control-plane metrics and the chart's own dashboards and alert rules are
switched off. What runs: the operator, one Prometheus, kube-state-metrics,
the scraping of the kubelets (CPU and memory per container), and Grafana.

The chart of the service contains a `ServiceMonitor`: "scrape `/metrics` on
the port named `http` of the pods behind this Service, every 15 s". The
operator turns it into the scrape configuration of Prometheus. The service
says itself how it is scraped; nobody edits a central configuration.
Prometheus does not call the Service address: it reads the list of pods
behind it and asks each pod, because every pod has counters of its own.

Queries used to check it (`sum by` because every pod is a series of its own):

```promql
sum by (route, status) (rate(embedding_service_requests_total[1m]))
histogram_quantile(0.95, sum by (le, route) (rate(embedding_service_request_duration_seconds_bucket[1m])))
(sum(rate(embedding_service_requests_total{status=~"5.."}[5m])) or vector(0))
  / sum(rate(embedding_service_requests_total[5m]))
max_over_time(embedding_service_requests_in_progress[1m])
sum by (model_version) (rate(embedding_service_requests_total[1m]))
```

Measured in the local cluster (mixed traffic for 150 s: 2,258 requests, of
them 107 with a wrong body and 113 to paths that do not exist):

| What | Result |
|---|---|
| `make monitoring` (downloads the images) | 102 s |
| Memory of the monitoring pods | Prometheus 178 MiB, operator 39 MiB, kube-state-metrics 20 MiB |
| From creating the ServiceMonitor to the first scrape | about 40 s |
| Targets | Both pods `up`, each with its own `pod` label and `model_version="3"` |
| One scrape of one pod | 55 samples, 7 to 10 ms |
| Request rate | 15.0 per second: `/predict` 200 10.4, `/similar` 200 3.0, `/predict` 422 0.8, `unmatched` 404 0.8 |
| Per pod | 7.6 and 7.4 per second |
| Share of 4xx answers | 10.5 % (220 of 2,258 sent) |
| Duration `/predict` | mean 11 ms, p50 13 ms, p95 24 ms |
| Duration `/similar` | mean 17 ms, p50 18 ms, p95 36 ms |
| CPU and memory of a service pod at that rate | 0.10 cores, 526 MiB |
| Series in Prometheus | about 14,000 in total, 110 of them from the two service pods |

Found by running it:

- The error ratio returned no data, not 0: no request had failed, so there was
  no series with a 5xx status to divide. `or vector(0)` makes "no errors" a
  zero. An alert on a query that returns nothing never fires.
- p50 (13 ms) is above the mean (11 ms). Both are in the bucket from 10 to
  25 ms, and a percentile is placed inside its bucket by a straight line: it
  is an estimate, as exact as the buckets are narrow.
- The copy of the pod label `model-version` on every series
  (`podTargetLabels`) lets the request rate and the errors be split by model
  version during a rollout, without a join.
- A new pod has a new name, so its counters are new series that start at
  zero; the series of the old pod end. `rate()` and `sum` handle this, a
  dashboard that shows the raw counter does not.
- `/metrics` is on the same port as the API. Whatever is put in front of the
  service for users later must not pass that path on.

### Grafana

The dashboard is a file in git, `charts/embedding-service/dashboards/embedding-service.json`,
and part of the release: the chart puts it into a ConfigMap with the label
`grafana_dashboard: "1"`. A container next to Grafana (a sidecar) watches all
namespaces for that label and hands the content to Grafana. Nothing is clicked
together in the UI, and a Grafana pod that is replaced has its dashboards
again. In the local cluster the dashboards can be looked at without a login
and not changed; the admin password is generated by the chart into the Secret
`monitoring-grafana`.

| Row | Panels | Question |
|---|---|---|
| 1 | Requests per second, server errors, duration p95, pods ready | Is it working right now? |
| 2 | Requests by route and status, duration p50 and p95 by route | Rate, errors, duration: what changed, and where? |
| 3 | Requests in progress per pod, requests per pod | Is a pod queueing? Is the load spread evenly? |
| 4 | Pods by model version, requests by model version, container restarts | Which model answers? Is a rollout in progress? |
| 5 | CPU per pod, CPU throttled, memory per pod, each with its limit | Is a pod close to what it was given? |

Rows 1 to 3 read the metrics of the service, row 4 also kube-state-metrics,
row 5 the kubelet. A change in Grafana is exported as JSON and committed; the
file in git is the dashboard.

Measured in the local cluster:

| What | Result |
|---|---|
| `make monitoring` with Grafana, first try | Failed after 5 min: the Grafana container was restarted in a loop |
| The same after raising Grafana's memory limit from 256Mi to 768Mi | 36 s, ready 20 s after the pod started |
| From `make deploy` to the dashboard being loaded by Grafana | under 10 s |
| Memory of the Grafana pod with the dashboard open | 494 MiB: Grafana 343 MiB, the two sidecars 75 MiB each |
| All panels under mixed traffic | Every query returned data: 14.3 requests per second, 0 % errors, p95 44 ms, 2 pods ready |
| Saving a change to the dashboard in Grafana, as admin | Refused: `Cannot save provisioned dashboard` (HTTP 400). The file in git is the only way in |
| A dashboard made by hand in Grafana, then the Grafana pod deleted | Gone (HTTP 404) with the new pod; the dashboard from the chart was back. Grafana keeps its own database in the pod |

Found by running it:

- **The 256Mi limit.** Grafana stayed at exactly 256 MiB, the kernel counted
  597,820 hits of the limit and no OOM kill, the port never opened, and after
  about 3 minutes the liveness probe had the container killed (exit code 137,
  reason `Error`, not `OOMKilled`). The same picture as the 520Mi pod of the service
  in "Resources": a limit just above what a process needs to start makes it
  crawl, not die. A memory limit is set from a measurement, not from a guess.
- **A rollout that failed on the laptop.** With Grafana running, a client
  sending 15 requests per second and the dashboard open, `make deploy
  MODEL_VERSION=4` failed: the new pod was not ready within 3 minutes and Helm
  rolled the release back. The dashboard showed it: the request rate fell to
  0, p95 rose to 10 s (the highest bucket, so "10 s or more"), 13 and 8
  requests were in progress on the two pods, and their probes timed out. The
  cause was not the service: the Docker VM (7.75 GiB, swap full) was stalled
  on memory for 27 % of those five minutes (`/proc/pressure/memory`). The
  same release had taken 20 s earlier that day.
- **Server errors stayed at 0 % during that time.** The pods answered
  everything, some after 10 s; the client had given up after 5 s. A timeout
  on the caller's side is not an error on the server's side, so an error
  ratio alone does not show such an outage. Duration and requests in progress
  do.
- **A step looks like a ramp.** Traffic that starts at once is drawn as a
  line that climbs for about a minute, because `rate()` averages over a
  window. The panels use Grafana's `$__rate_interval`, which is at least four
  scrape intervals (here 1 minute).

### Alerts

A dashboard needs someone to look at it. An alert rule is a query that
Prometheus runs every 15 s by itself. The rules are a `PrometheusRule` in the
chart (`templates/prometheusrule.yaml`): like the ServiceMonitor and the
dashboard, they are released with the service.

An alert has three states. `inactive`: the query returns nothing. `pending`:
it returns something, but not yet for as long as `for` says. `firing`: it has
for that long. `for` keeps a short spike from waking anyone.

| Alert | Fires when | For | Severity |
|---|---|---|---|
| `EmbeddingServiceErrors` | More than 1 % of the answers of the last 5 min are 5xx | 5 min | critical |
| `EmbeddingServiceSlow` | p95 of the model routes over 5 min is above 0.5 s | 5 min | critical |
| `EmbeddingServiceQueueing` | A pod had more than 4 requests in progress on average over 5 min | 5 min | warning |
| `EmbeddingServiceDown` | Prometheus can scrape no pod of the service (`absent(up == 1)`) | 2 min | critical |
| `EmbeddingServicePodsUnavailable` | The Deployment has pods that are not ready | 10 min | warning |
| `EmbeddingServiceRestarting` | A container was restarted more than twice in 30 min | none | warning |
| `EmbeddingServiceMixedModelVersions` | Two versions of the classifier are serving | 15 min | warning |

| Decision | Why |
|---|---|
| The critical alerts are about what a caller notices: errors, slowness, no service | A person is woken up for a symptom. "CPU is high" is not a reason to wake anyone if the answers are fast |
| Slowness and queueing have alerts of their own | In the rollout that failed (see "Grafana") the error ratio stayed at 0 % while callers timed out. An alert on errors alone would have been silent |
| `EmbeddingServiceDown` uses `absent()` | A pod that is gone leaves no series. A query on its metrics returns nothing, and an alert on nothing never fires |
| The mixed-versions alert | The model version is part of the release (see "Releasing a model version"); two versions for longer than a rollout takes means one stopped half-way |
| Each alert names the dashboard panels to look at | The person who gets it at night should not have to search |
| The thresholds are fixed in the template | They are a starting point (normal p95 is about 40 ms). They belong to an agreed service level once there is one |
| No Alertmanager in the local cluster | Prometheus decides that an alert fires; sending it to a person (grouping, silencing, a pager or a chat channel) is Alertmanager's job and needs a receiver. Locally the alerts are read in Prometheus under `/alerts` |

Tried in the local cluster: 120 callers at once for 8 minutes, far more than
two pods with one CPU each can serve.

| What | Result |
|---|---|
| From `make deploy` to the rules being loaded by Prometheus | about 80 s |
| At rest | All 7 rules `inactive`, health `ok` |
| Throughput under the overload | 133 requests per second, about 70 per pod; 63,685 answered, 0 failed, 0 server errors, 0 restarts |
| Duration for the caller | p50 850 ms, p95 2.1 s, max 5.3 s. Prometheus estimated p95 at 2.4 s (bucket from 1 to 2.5 s) |
| CPU of a pod | 0.95 to 0.98 cores of a limit of 1; throttled in 56 % of the periods |
| Requests in progress per pod | 50 to 70 on average |
| `EmbeddingServiceSlow` | `pending` 5 s after the load started, `firing` exactly 5 min later |
| `EmbeddingServiceQueueing` | One alert per pod; `pending` after 20 s and 80 s, each `firing` 5 min after that |
| After the load stopped | Both alerts back to `inactive` after about 5 min |
| The other five alerts | Stayed `inactive`. They were loaded and evaluated, but not made to fire |

Found by running it:

- The pods stayed ready and were not restarted with 60 requests waiting in
  each: the probe endpoints do not wait in the queue of the model.
- An alert that looks at 5 minutes takes 5 minutes to notice that it is over.
  With `for: 5m` on top, a person hears of an outage after 5 minutes at the
  earliest. Shorter windows react faster and also fire on short spikes.
- The queueing alert fired once per pod, the slowness alert once for the
  service. An alert without `sum` gives one alert per series; 20 pods would
  mean 20 messages, unless Alertmanager groups them.
- Nothing failed for the caller in the sense of an error: all 63,685 requests
  were answered. Overload shows as waiting, not as errors, as long as callers
  are patient.

## Project layout

```
params.yaml                    All pipeline parameters
Dockerfile                     Container image of the inference service
.dockerignore                  What may be sent to the Docker build
k8s/
  kind-cluster.yaml            The local Kubernetes cluster (kind), as a file
  mlflow-external.yaml         Namespace (with its pod security rule), and a cluster name for the MLflow server on the laptop
  monitoring-values.yaml       Which parts of kube-prometheus-stack run in the local cluster (Prometheus, Grafana)
charts/embedding-service/      Helm chart of the inference service
  Chart.yaml                   Name and version of the chart
  values.yaml                  The settings and their defaults
  dashboards/
    embedding-service.json     The Grafana dashboard of the service
  templates/
    _helpers.tpl               Labels shared by the templates
    deployment.yaml            Deployment: pods, probes, resources, security context
    service.yaml               Service: one address for the pods
    servicemonitor.yaml        Tells Prometheus to scrape the pods (optional)
    dashboard.yaml             ConfigMap that carries the dashboard to Grafana
    prometheusrule.yaml        The alert rules of the service (optional)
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
    released_version.py        Prints the version "champion" points to (used by "make deploy")
  service/
    __init__.py                Limits library thread pools before they are loaded
    app.py                     FastAPI application: startup, endpoints
    catalog.py                 Catalog vectors in memory, similarity search
    metrics.py                 Prometheus metrics of the service
    registry.py                Loads the classifier (pinned version or alias), checks it matches the service
    schemas.py                 Request and response bodies
tests/                         Unit tests (no network, no model download)
```

## Checks

Lint, format and tests must pass before every push.

```bash
make check
```
