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
- [x] 3. Helm chart, HPA, Prometheus metrics, Grafana dashboard, alert rules, load test, model rollout and rollback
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
| [Terraform](https://developer.hashicorp.com/terraform) | Creating and deleting the AWS resources (stage 4 only) | 1.16 |
| [AWS CLI](https://aws.amazon.com/cli/) | Signing in to AWS, pushing the image (stage 4 only) | 2.36 |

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

Choosing the version to release is an alias move, not a rebuild. The alias
says which version the next deploy gives the pods (see "Releasing a model
version"); it changes no running pod.

```bash
make promote             # champion -> the candidate version
make promote VERSION=1   # champion -> version 1
```

## Inference service

At startup the service loads the embedding model,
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
| `INFERENCE_QUEUE_LIMIT` | 10 | Requests a process takes in at the same time: the ones in the models and the ones waiting. One more is refused at once with 503 (see [Load shedding](#load-shedding)) |
| `CONNECTION_MAX_AGE_SECONDS` | 30 | Seconds after which the process ends a connection of a caller with `Connection: close` on an answer; 0 means never (see [Autoscaling](#autoscaling)) |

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
| `replicaCount` | 2 | Differs by environment. Not used when the autoscaler is on |
| `autoscaling.enabled` | `false` | The autoscaler needs the metrics API in the cluster. `make deploy` sets it to `true` when the API is there (see "Autoscaling") |
| `autoscaling.minReplicas`, `autoscaling.maxReplicas` | 2, 5 | What an environment needs at least and can pay for at most |
| `autoscaling.targetCPUUtilizationPercentage` | 65 | Follows from the load test of the environment |
| `mlflow.trackingUri` | `http://mlflow:5001` | Where the registry is differs by environment |
| `resources` | 1 CPU, 1Gi | A node type with another CPU may need other numbers |
| `inference.queueLimit` | 10 | How many requests a pod takes in before it answers "busy". It depends on how fast a CPU of the environment is and is measured with the overload test (see "Load shedding") |
| `connection.maxAgeSeconds` | 30 | How long a caller keeps one connection, and so how long a new pod waits for its share of the traffic. About the time the autoscaler of the environment needs to add a pod |
| `shutdown.drainSeconds` | 10 | How long a pod goes on serving after it was told to go. The time the environment needs to stop sending it new connections: a moment inside a cluster, longer behind a load balancer (see "Rollout without lost requests") |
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

The failed requests at the moment an old pod is removed were solved later
(see "Rollout without lost requests"), and the three cases were measured
again with more traffic (see "Model release and rollback under load"). The
registry is still needed when a pod starts, also with a pinned number.

### Metrics

The service keeps counters in memory and shows them as text on `GET /metrics`,
in the Prometheus format. It sends nothing anywhere: Prometheus fetches the
page.

| Metric | Type | Labels | Answers |
|---|---|---|---|
| `embedding_service_requests_total` | counter | `route`, `status` | How many requests per second, and what share fails |
| `embedding_service_request_duration_seconds` | histogram | `route` | How long a request takes (percentiles), from arrival to answer, waiting included |
| `embedding_service_requests_in_progress` | gauge | | How many requests are in the process right now; above 1 means a queue |
| `embedding_service_connections_closed_total` | counter | | How many connections the pod asked its callers to close because they were old enough (see "Autoscaling") |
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
| `EmbeddingServiceErrors` | More than 1 % of the answers of the last 5 min are 5xx. A request refused as "busy" (503) is one of them | 5 min | critical |
| `EmbeddingServiceSlow` | p95 of the model routes over 5 min is above 0.25 s | 5 min | critical |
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
| The thresholds are fixed in the template | 1 % of errors and 0.25 s are the service level objectives of the service (see "Service level objectives"); the load test checks the same two numbers. In the overload trial below the threshold for slowness was still 0.5 s |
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

### Load test

Before the number of pods is left to an autoscaler, three things have to be
known: how many requests one pod can answer, what a caller sees shortly before
that point, and what happens beyond it. A load test answers them with numbers.

```bash
make loadtest                        # 20 requests per second for 1 minute, to /predict
make loadtest RATE=40 DURATION=3m
make loadtest RATE=40 ENDPOINT=/similar
make loadtest RATE=60 TEXTS=names    # product names only, no descriptions
```

The test is [k6](https://k6.io/) running as a Job in the cluster, in a
namespace of its own (`loadtest`). Nothing is installed on the laptop; the
nodes pull the image `grafana/k6:2.4.0`.

| Decision | Why |
|---|---|
| The generator runs in the cluster and calls the Service by name | That is the path another service would take. A tunnel from the laptop (`make forward`) would measure the tunnel |
| The rate of requests is set, not the number of callers (an "open" model, k6 executor `constant-arrival-rate`) | Shoppers do not wait for each other. With a fixed number of callers that each wait for their answer (a "closed" model, as in the trial under "Alerts"), a slow service is sent fewer requests: 120 callers got 133 answers per second and no errors from a service that was far over its limit |
| A caller gives up after 5 s | Without a timeout an overloaded service has no failed requests, only slower and slower ones |
| The report shows percentiles, not the average | At 55 requests per second the median was 15 ms and the p95 139 ms. The average (30 ms) describes neither |
| The texts are a name and a description, as in the catalog | The cost of a request is the length of its text (see the last row of the table below) |
| The script (`loadtest/constant-rate.js`) and the settings of a run are ConfigMaps, the Job is a file | The test is versioned with the service, and a result can be repeated |
| The generator has no CPU limit | A throttled generator sends late and reports its own delay as the delay of the service |
| The k6 version is pinned and its usage report switched off | Numbers of two days are comparable only if the same tool made them; the test sends nothing outside the cluster |

Measured: `/predict`, one minute per rate, pods with 1 CPU and 1 GiB. All on
one laptop (generator, pods and Prometheus share the same 12 cores), so the
numbers show the shape, not what a server would reach.

One pod:

| Requests per second sent | Failed | p50 | p95 | CPU used (about) | Requests in progress, highest value scraped |
|---|---|---|---|---|---|
| 10 | 0 % | 18 ms | 24 ms | 0.2 cores | 1 |
| 20 | 0 % | 15 ms | 19 ms | 0.3 | 1 |
| 40 | 0 % | 14 ms | 20 ms | 0.55 | 1 |
| 50 | 0 % | 15 ms | 36 ms | 0.75 | 1 |
| 55 | 0 % | 15 ms | 139 ms | 0.85 | 1 |
| 60 | 0 % | 15 ms | 361 ms | 0.9 | 2 |
| 65 | 0 % | 655 ms | 1.15 s | 1.0 | 60 |
| 70 | 17 % (timeout) | 2.8 s | 5 s | 1.0 | 300 |
| 80 | 70 % (timeout) | 5 s | 5 s | 1.0 | 1350 |

Two pods:

| Requests per second sent | Failed | p50 | p95 | Requests per pod |
|---|---|---|---|---|
| 60 | 0 % | 16 ms | 43 ms | 36 % and 64 % |
| 100 | 0 % | 33 ms | 124 ms | 51 % and 49 % |
| 115 | 0 % | 838 ms | 1.44 s | 47 % and 53 % |
| 130 | 43 % (timeout) | 4.7 s | 5 s | 48 % and 52 % |

| What | Result |
|---|---|
| CPU time of one request (name and description) | about 15 ms, so one core cannot answer more than about 67 per second; measured limit 61 to 63 |
| The same with the name only, at 60 per second | p50 8 ms, 0.5 cores: about 9 ms per request |
| Answers per second that reached a caller in time, from one pod, when 65, 70 and 80 are sent | about 63, 50 and 20 |
| Pods during all of it | Stayed ready, 0 restarts |
| The generator | 0.02 to 0.08 cores, 24 to 192 MiB |

Found by running it:

- The limit is a cliff, not a slope. Up to 50 requests per second per pod
  nothing shows; at 60 the slowest 5 % wait 20 times longer than the median;
  at 65 every request waits. One model call runs at a time, so a pod is a
  queue with one counter, and a queue grows without end as soon as arrivals
  are faster than service.
- The slow answers start at about 85 % CPU, not at 100 %. An autoscaler that
  adds pods at "CPU above 90 %" would add them after callers have noticed.
  The target for step 8 comes from this table: about 45 requests per second
  per pod, or about 65 % CPU.
- Beyond the limit a pod gets worse than its limit. With 80 requests per
  second sent to one pod, 20 answers per second reached a caller in time,
  instead of about 60:
  callers left after 5 s, the pod did not know and still computed their
  answers (1350 requests in progress, with 400 callers at most). The pod
  itself stayed ready the whole time, so nothing in Kubernetes reacted.
  The service has no limit on how many requests may wait.
- Two pods did not reach twice one pod: about 110 per second, not 124. Both
  share the laptop's CPU with everything else, so how much of that is the
  test bench is not known.
- With two pods and 100 per second, the p95 was 124 ms; one pod at 50 had
  36 ms. A Service does not send a request to the pod that is free: it picks
  a pod for a connection, at random, and a connection stays where it is. At
  60 per second over few connections, one pod got 64 % of the requests.
- The text decides the cost. A request with a description needs about 15 ms
  of CPU, one with only a name about 9 ms. A capacity number without the
  payload it was measured with says little.
- About once a minute, always at the same second, requests were slow for
  about a second (up to 1.5 s for the caller) at any rate. A first
  explanation was the memory limit: the container's memory, page cache
  included, sat exactly at 1 GiB. A run with a limit of 2 GiB had the same
  stalls, so that was not it. Sampled every 50 ms, the model thread was on a
  CPU during a stall, not waiting for one and not blocked, and still fewer
  calls finished. In the one minute that was sampled on the Mac itself,
  that second had a burst of other work (the macOS kernel and a browser).
  The laptop is the likely cause; that is not proven. Until the service runs
  on machines of its own (stage 4), p50 and p95 of a run are usable here and
  p99 is not.

### Service level objectives

A load test without a pass mark only produces numbers. A service level
objective (SLO) is the pass mark: a promise about what callers get, written as
a share of requests. What is measured is the indicator (SLI); the part that
may go wrong is the error budget.

| Objective | Indicator | Error budget |
|---|---|---|
| Requests succeed | Share of requests that get an answer that is not an error | 1 % |
| Requests are fast | Share of the answered requests that took at most 250 ms | 5 % |

The same two numbers are checked in two places:

| Where | Question | When |
|---|---|---|
| `loadtest/slo.js`, as k6 thresholds | Would this release keep the promise? | Before it serves anyone. A run that misses one makes k6 exit with code 99, the Job fail and `make loadtest` fail |
| `EmbeddingServiceErrors` and `EmbeddingServiceSlow` in the chart | Is the promise being kept? | While it serves |

```bash
make loadtest RATE=80 DURATION=2m    # ends with "The run kept the service level objectives."
make loadtest-ramp PEAK=160          # from 20 to 160 requests per second in 2 min, 2 min there, down again
make loadtest-ramp PEAK=90 RAMP=3m HOLD=5m
```

The share of fast requests as Prometheus sees it:

```promql
sum(rate(embedding_service_request_duration_seconds_bucket{route!="unmatched", le="0.25"}[5m]))
  / sum(rate(embedding_service_request_duration_seconds_count{route!="unmatched"}[5m]))
```

| Decision | Why |
|---|---|
| 250 ms, not 200 or 300 | It is a bucket limit of the duration histogram. Prometheus then counts the fast requests exactly; any other value would be estimated inside a bucket |
| Only answered requests are timed | A refusal ("busy", 503) takes a millisecond. Counted as a fast request, it would make the service look faster the more it refuses. A refusal counts against the first objective and is left out of the second, in the test (`expected_response:true`) and in the histogram of the service |
| p95, not p99 | On the laptop p99 measures the laptop (see "Load test"). With machines of its own the objective can be made stricter |
| The values come from the measurement | Below 50 requests per second per pod the p95 was under 50 ms, so 250 ms leaves room. They are first values: real ones are agreed with the people who own the product pages |
| The numbers are written twice (test and alert), with a comment in each that names the other | They are read by two tools. One place would need a step that generates the other |
| A ramp as a second scenario (`loadtest/ramp.js`) | Traffic after a campaign e-mail grows within minutes. It is the test the autoscaler has to pass in step 8 |

Measured with two pods (their limit is about 110 requests per second):

| Run | Result |
|---|---|
| 80 per second for 2 min | Passed: p95 75 ms, 0 of 9,601 failed |
| 115 per second for 1 min | Failed on duration: p95 2.4 s, 0 % failed. `make` ended with an error |
| Ramp to 90 | Passed: p95 75 ms, 0 of 20,249 failed |
| Ramp to 160 | Failed on both: 77 % of 33,218 requests failed, p95 5 s (the timeout) |

These runs were made before the service had a limit on waiting requests
(see "Load shedding" for the same runs with it).

The ramp to 160, second by second (from Prometheus and the access log):

| Seconds | Requests sent per second | What happened |
|---|---|---|
| 0 to 105 | 20 rising to about 100 | More than 99 % of the answers within 250 ms |
| 120 | about 115 | 89 % within 250 ms; 35 requests in progress |
| 135 | about 135 | 68 %; 362 in progress |
| 150 to 270 | 160 | No answer reached a caller any more. Requests in progress grew by about 100 every second |
| 270 to 330 | Back to 20 | Still no answer in time: every new request stood behind about 14,000 others |
| 300 | 20 | Highest value: 15,183 requests in progress in two pods |
| about 400 | 0 (the test had ended at 337) | Requests in progress back to 0 |

Found by running it:

- Two minutes of too much traffic made the service useless for more than
  three, and it did not come back when the traffic did. From second 150 on,
  everything the pods computed was for callers that had given up. A request
  that arrived when traffic was normal again waited behind all of them.
- While that went on the two pods finished 54 to 61 requests per second
  together, half of what they manage at their limit, with both CPUs full.
  Why they were that slow was not measured.
- A pod held up to 962 MiB of its limit of 1 GiB: every waiting request is
  kept in memory. A longer peak would have ended in the container being
  killed for memory, and its share of the traffic landing on the other pod.
- The pods were ready the whole time and were not restarted. Nothing in
  Kubernetes saw a problem.
- `EmbeddingServiceErrors` stayed silent: the server answered every request
  with 200, so it had no errors to count. `EmbeddingServiceSlow` and
  `EmbeddingServiceQueueing` fired at second 225, 75 s after the last answer
  had reached a caller. They were that early only because a run a few
  minutes before had left them `pending`. Counted from second 120, when the
  p95 crossed 250 ms, `for: 5m` would have fired them at about second 420,
  after the test was over. Both stopped about 6 min after the test.
- `EmbeddingServiceSlow` carries no `namespace` label: its query sums over
  everything but the bucket (`sum by (le)`), and the labels are gone with
  it. A search for the alerts of the namespace did not show it, and a rule
  in Alertmanager that routes by namespace would not match it either. Since
  then every alert sets the label itself (see "Load shedding").
- About 12,000 waiting requests were gone within 45 s after the generator
  had stopped, faster than two pods can compute that many answers. They were
  counted as answered with 200. How they ended is not explained yet.
- Missing in the service at that point: a limit on how many requests may
  wait, with an immediate "busy" answer (503) for the rest. Adding pods
  (step 8) makes the limit higher; it does not change what happens beyond
  it. The next section adds the limit and repeats this run.

### Load shedding

A service that takes in every request has no limit on how long a request
waits. Under too much traffic the wait grows past what callers accept, and
from then on the service works for nobody (the ramp to 160 above). Load
shedding is the limit: a pod takes in as many requests as it can answer in
time and tells the others "busy" at once. Some callers are refused so that
the rest are served.

| What | How |
|---|---|
| The limit | `INFERENCE_QUEUE_LIMIT` (chart value `inference.queueLimit`), 10 per pod: the request in the model and the ones waiting for it |
| A request beyond it | `503 Service Unavailable` with `Retry-After: 1`, within a millisecond, before any work is done for it |
| Where it is checked | A FastAPI dependency (`admit` in `service/app.py`) on `/embed`, `/predict` and `/similar` |
| In the metrics | Counted in `embedding_service_requests_total{status="503"}`; not in the duration histogram |
| To see the value | `/info` returns `inference_queue_limit` |

```bash
make loadtest-ramp PEAK=160    # overload: about a quarter is refused, the rest is answered in time
make loadtest RATE=80 DURATION=2m
curl -s http://127.0.0.1:8000/info    # with "make forward": "inference_queue_limit": 10
```

| Decision | Why |
|---|---|
| Refuse before the work, not after a wait | A request that waits and then times out has cost a place in the queue and, in the end, the CPU for an answer nobody reads. The check runs on the event loop, before the request is handed to the thread that calls the model |
| 503, not 429 | 429 means "you send too much" and belongs to a limit per caller. Here the service as a whole is busy, whoever asks |
| `Retry-After` | Without it callers repeat the request at once and add to the traffic that caused the refusal |
| A counter in the process, no lock | All requests of a process pass the check on one event loop, and between the comparison and the increment nothing else runs |
| The health endpoints are not limited | A busy pod that fails its probes is restarted or taken out of the Service, and its traffic lands on the others |
| A pod that refuses stays ready | It still answers as many requests as it can. Taking it out would move its whole share to the other pod |
| Refused requests are counted but not timed | A refusal takes a millisecond; in the histogram it would make the p95 better the more is refused (see "Service level objectives") |
| The limit is a value of the chart | It follows from how long one request takes on the CPU of the environment |

The ramp to 160 requests per second with two pods, three times:

| | No limit | Limit 16 | Limit 10 |
|---|---|---|---|
| Answered with 200 | 23 % of 33,218 | 76 % of 33,899 | 77 % of 33,869 |
| Refused with 503 | none | 23.9 % | 23.0 % |
| Timed out at the caller (5 s) | 77 % | none | none |
| p95 of the answered requests | 5 s | 335 ms | 194 ms |
| Answers per second at the peak | none reached a caller | about 105 | about 105 |
| Most requests in progress | 15,183 | 32 | 20 |
| Memory of a pod | up to 962 MiB, rising | about 730 MiB, flat | about 600 MiB, flat |
| After the traffic was back at 20 per second | No answer in time until the test ended | 99.7 % within 250 ms in the first sample | 100 % within 250 ms in the first sample |

80 requests per second for 2 minutes with two pods (normal traffic):

| | No limit | Limit 10 | Limit 16 |
|---|---|---|---|
| p95 of the answered requests | 75 ms | 109 ms | 124 ms |
| Refused | 0 of 9,601 | 90 (0.93 %) | 147 (1.53 %) |
| Result of the run | passed | passed | failed on the share of errors |

Found by running it:

- The first limit was calculated and was wrong. 250 ms divided by 15 ms per
  request gives 16. Under overload 95 % of the answers then took up to
  335 ms: a pod at its limit needs about 19 ms per request, and when the
  queue is full all the time every request waits the longest wait, not an
  average one. The limit was lowered until the measured p95 was under 250 ms.
- With the limit the two pods answered about 105 requests per second during
  the overload, as many as they can. Without it they had answered nobody.
  Everything above the capacity was refused; the limit does not add
  capacity. That is the job of more pods (step 8).
- The service was back the moment the traffic was: there was no backlog to
  work off.
- The 194 ms are the result of one ramp. Two later runs with the limit of
  10 gave 212 ms (the ramp again) and 276 ms (150 requests per second for
  one minute). On this laptop the limit keeps the p95 near 250 ms, not
  safely under it.
- At normal traffic about 1 % of the requests are now refused, and the size
  of the limit did not decide how many: the run with 16 refused more than
  the run with 10. The pod logs show all 147 refusals of that run in three
  moments of 1 to 3 seconds, in both pods in the same second. Those are the
  stalls of the laptop (see "Load test"): for a moment no pod computes, 40
  requests per second keep arriving at each, and the queue is full after a
  quarter of a second. Without a limit the same stalls showed as a slow p99
  and nothing failed.
- So the limit turns "a few callers wait long" into "a few callers are
  refused". That is a gain only for a caller that tries again: one second
  later the stall is over. The load test does not retry, so it counts every
  refusal as a failed request, and a run at 80 per second now ends near the
  1 % mark and can pass or fail.
- `EmbeddingServiceErrors` now sees an overload. Without the limit it had
  stayed silent, because the server answered everything with 200. In the run
  with limit 16 it was `pending` from second 165 and `firing` from second
  465 (the next run had started at second 405).
- Every alert now carries `namespace: embedding`: the rule sets the label
  itself instead of relying on the query to keep it. Checked in Prometheus
  with `ALERTS{namespace="embedding"}`, which now returns
  `EmbeddingServiceSlow` too.
- `make deploy` failed once during this work: the image tag contains a hash
  of the uncommitted changes, an edit to this file changed the hash, and no
  image with the new tag was on the nodes. Helm waited 3 minutes and rolled
  back to the last good revision by itself. `make deploy IMAGE_TAG=...`
  with the tag that had been built deployed it.

Not done:

- Callers that retry. A real caller would wait the `Retry-After` time and
  try again, with a limit on the number of tries. The k6 script sends each
  request once.
- A deadline per request. A request that is taken in and then waits longer
  than its caller does is still computed.
- A limit in front of the pods. An ingress or a service mesh can refuse
  before a request reaches a pod, and can send each request to the pod with
  the fewest in progress. The Service of the cluster spreads connections,
  not requests.

### Autoscaling

A fixed number of pods is too many at night and too few after a campaign
e-mail. A HorizontalPodAutoscaler (HPA) is a control loop of the cluster that
changes the number of pods of a Deployment so that a measured value stays
near a target. Every 15 s:

```
wanted pods = current pods x (measured value / target), rounded up
```

Two pods at 72 % CPU with a target of 65 %: 2 x 72 / 65 = 2.2, so 3 pods.
A difference of less than 10 % changes nothing.

| What | How |
|---|---|
| Where the CPU numbers come from | metrics-server (`make metrics-server`): it asks every kubelet every 15 s and offers the latest values through the Kubernetes API (`metrics.k8s.io`). `kubectl top` reads the same API. It keeps no history; Prometheus is not involved |
| The autoscaler | `templates/hpa.yaml` in the chart, switched on with `autoscaling.enabled`. `make deploy` switches it on when the cluster has the metrics API |
| The numbers | At least 2 pods, at most 5, target 65 % of the CPU a pod requests |
| The Deployment | Does not set `replicas` when the autoscaler is on |

```bash
make metrics-server                                          # once per cluster
kubectl --context kind-embedding top pods -n embedding       # CPU and memory of each pod, now
make deploy                                                  # the release now contains the autoscaler
kubectl --context kind-embedding -n embedding get hpa --watch
make loadtest-ramp PEAK=160                                  # in a second terminal
```

| Decision | Why |
|---|---|
| CPU as the measured value | A request costs about 15 ms of CPU (see "Load test"), so CPU follows the traffic, and it needs nothing but metrics-server. Its weakness: it ends at 100 %. A pod that refuses half of its requests looks the same as one that is just full |
| 65 % | Measured: a pod answers fast up to about 45 requests per second, which is 65 % of its CPU; from 85 % on the wait grows quickly. The room in between carries the traffic while a new pod starts |
| Percent of the request, and requests equal limits | "Utilization" is measured against `resources.requests`. With a request of half a CPU and a limit of one, a full pod would read 200 %. Tried: with that request the autoscaler read 134 % at 80 requests per second and went to the maximum of 5 pods within a minute; with a request of one CPU the same traffic reads 74 % and asks for 3 |
| At least 2 | One pod can be lost (a node, a rollout) while the other serves |
| At most 5 | What the laptop runs next to the load generator and Prometheus. Beyond the maximum the pods refuse (see "Load shedding"): the two mechanisms belong together |
| No `replicas` in the Deployment | The autoscaler writes that field. A chart that writes it too would set the number of pods back at every deploy |
| The default behaviour | More pods at once (at most double, or 4 more, per 15 s). Fewer pods only when the measured value has asked for fewer during all of the last 5 minutes: traffic that comes back within minutes should not find the pods gone |
| metrics-server is installed apart from the service | It belongs to the cluster. On EKS it is an add-on that the platform team installs |

The ramp from 20 to 160 requests per second, starting with two pods:

| Second | What happened |
|---|---|
| 0 to 96 | 2 pods; the CPU value of the autoscaler rose from 9 % to 61 % |
| 112 | 72 %: the autoscaler asked for 3 pods |
| 122 | The third pod was ready, 10 s after the decision |
| 142 | The autoscaler showed 97 % and did not ask for more: the new pod had no measurement yet and was counted as 0 % |
| 158 to 300 | 3 pods, 58 to 66 %: at the target. 160 requests per second arrived |
| 332 | End of the test |
| 606 | Back to 2 pods, 5 minutes after the CPU value had fallen below the target |

| | 2 pods, no autoscaler | With the autoscaler (3 pods from second 122) |
|---|---|---|
| Answered with 200 | 77 % of 33,869 | 74 % of 33,899 |
| Refused with 503 | 23.0 % | 25.7 % |
| p95 of the answered requests | 194 ms | 212 ms |
| Answers per second at the peak | about 105 | about 107 |

The third pod changed nothing. At the peak:

| Pod | Answered per second | Refused per second | CPU cores |
|---|---|---|---|
| Old pod 1 | 51 | 28 | 0.94 |
| Old pod 2 | 52 | 29 | 0.96 |
| New pod | 0 | 0 | 0.00 |

Found by running it:

- The new pod got no request at all. The load generator keeps its
  connections open and sends every request over a connection it already
  has. The Service chooses a pod when a connection is opened, not for each
  request, and all connections had been opened before the third pod
  existed. It is the cause of the uneven split between two pods in "Load
  test", in a worse form.
- The autoscaler could not see it. It looks at the average: two full pods
  and an idle one are (94 + 96 + 0) / 3 = 63 %, which is the target. From
  its point of view the work was done, while a quarter of the requests was
  refused.
- This is not a property of the test tool. Every caller that reuses
  connections behaves like this: another service with a connection pool, a
  proxy. More pods help only if something spreads requests, not
  connections, or if connections are closed from time to time. The two
  ways out are a proxy in front of the pods that balances per request (an
  ingress or gateway; on AWS the load balancer), or a service that ends its
  connections after a while. The second is built below.
- Switching the autoscaler on cost one pod for about 10 s. The deploy that
  removed `replicas` from the Deployment let the field fall back to its
  default of 1, and a pod was stopped. In the same second the autoscaler set
  it to its minimum of 2 (`Current number of replicas below
  Spec.MinReplicas`) and a new pod started. It happens once, at the switch.
- A later `make deploy` with 3 pods running left them at 3.
- From the decision to a ready pod took 10 s here, because the image is on
  the node and the models load in about 8 s. With an image that has to be
  pulled, or a node that has to be added first, it is minutes.
- metrics-server answered 9 s after its installation.

**Giving new pods their share.** The service now ends every connection after
about 30 s (`CONNECTION_MAX_AGE_SECONDS`, chart value
`connection.maxAgeSeconds`). It does not cut the connection: it adds the
header `Connection: close` to one answer. The caller reads the answer, closes
the connection and opens a new one for its next request, and the Service
chooses a pod again.

Checked on one connection with one request per second: the 28th answer came
with `Connection: close` after 27.1 s, status 200, and the next connection
was ended after 28.1 s. No request failed.

| Decision | Why |
|---|---|
| A header on an answer, not a closed socket | The caller knows before it sends the next request. A server that closes a quiet connection may do so in the moment the caller sends on it, and that request fails |
| An age in seconds, not a number of requests | Callers differ. The load generator here sends about one request per second on a connection, a busy service may send a hundred. What matters is how long a new pod waits for traffic, and that is a time |
| 30 s | About what the autoscaler needs to add a pod (15 s to decide, 10 s to start). Longer leaves a new pod idle; much shorter only costs the callers handshakes |
| Each connection gets its own age between 24 and 36 s | Callers that connected in the same second would otherwise all reconnect in the same second, every time |
| The process remembers connections by the address and port of the caller (`service/connections.py`) | The web server does not tell the application when a connection opens or closes. Entries of connections that the caller closed itself are dropped after a while |
| On every route | One rule. Probes open a new connection for each check anyway |
| A counter, `embedding_service_connections_closed_total` | To see that it happens: 4.6 per second at the peak of the test, with 160 connections of about 30 s |

The ramp again, with the autoscaler in all three runs:

| | 20 to 160 in 2 min, connections kept | 20 to 160 in 2 min, connections end after 30 s | 20 to 140 in 6 min, connections end after 30 s |
|---|---|---|---|
| Answered with 200 | 74 % of 33,899 | 85 % of 33,899 | 96 % of 49,199 |
| Refused with 503 | 25.7 % | 14.8 % | 3.9 % |
| p95 of the answered requests | 212 ms | 277 ms | 198 ms |
| Pods | 2, then 3 (second 122) | 2, 3 (122), 4 (188), 5 (245) | 2, 3 (255), 4 (373), 5 (459) |
| Most answers per second | about 107 | about 140 | about 137, nearly all that arrived |
| Answers per second of each pod at the peak | 51, 52, 0 | 37, 30, 28, 26, 22 | not sampled |

```bash
make loadtest-ramp PEAK=140 RAMP=6m HOLD=2m    # the third run
```

Found by running it:

- New pods now get their share. The third pod answered 35 requests per
  second within 40 s of being ready.
- The autoscaler follows traffic that grows by 20 requests per second per
  minute, and not traffic that grows by 70. One step takes about a minute:
  up to 15 s until metrics-server has the higher CPU value, up to 15 s until
  the loop runs, 10 s for the pod to start, up to 36 s until the connections
  have moved. And one step added one pod, which is worth about 45 requests
  per second. CPU cannot ask for more: it ends at 100 %, so two full pods
  read as "a little too much" whether they refuse 5 % or 50 %.
- What was still refused in the slow ramp came in bursts: in the second
  after :16 of most minutes (75, 55, 68 and 69 refusals within one second;
  the stalls of the laptop, see "Load test"), and in the half minute before
  a new pod had its share.
- The share of failed requests stayed above the objective of 1 % in all
  three runs. During a scale-out some requests are refused, and the load
  test counts each of them. A caller that waits the `Retry-After` second and
  tries again would have been answered.
- 140 requests per second took 5 pods; by the numbers of "Load test" 4
  should do. With several pods busy at once an answer cost about 20 ms of
  CPU instead of 15 (27 ms with five pods in the fast ramp). The laptop has
  6 fast and 6 slow cores, which is the likely reason; it was not verified.
  Capacity measured on a laptop does not carry over to a cluster.
- After the fast ramp the pods went from 5 to 4 and then to 2, about 4.5
  minutes after the test had ended.

Not done:

- A measured value that does not end at 100 %, such as requests per second
  and pod (through the custom metrics API, or KEDA). The autoscaler could
  then add several pods in one step.
- More pods before a known peak (a campaign e-mail has a send time):
  a higher minimum for those hours.
- A caller that retries (see "Load shedding").

### Rollout without lost requests

Every release replaces the pods: a new image, a new model version, a changed
setting. A rollout that loses requests makes every release a small outage,
and releases become rare. Measured first, as it was: 60 requests per second
to two pods, and a deploy of another image tag after 40 seconds.

| | Before, run 1 | Before, run 2 | With the changes, run 1 | With the changes, run 2 |
|---|---|---|---|---|
| Requests | 8,964 | 9,001 | 8,968 | 9,000 |
| Got no HTTP answer | 21 | 21 | 1 | 0 |
| of these `connection refused` | 19 | 20 | 0 | 0 |
| of these `connection reset` | 2 | 1 | 1 | 0 |
| Refused as busy (503) | 294 | 162 | 295 | 91 |
| p95 of the answered requests | 190 ms | 147 ms | 156 ms | 104 ms |
| From the first new pod to the last old pod gone | 31 s | 25 s | 41 s | 39 s |

All 42 requests without an answer of the first two runs fell into the two
seconds in which an old pod was removed.

**Why.** When a pod is to be removed, two things start at the same moment.
The kubelet tells the process to stop (SIGTERM), and the pod is taken out of
the list of addresses behind the Service, a change that every node has to
hear of before it stops sending the pod new connections. The process is
faster: uvicorn stops listening at once and is gone 100 ms later. For a
moment new connections still arrive at an address where nobody listens.

**The changes**, all in the Deployment of the chart:

| What | How | Why |
|---|---|---|
| A wait before the process is told to stop | `lifecycle.preStop.sleep`, 10 s (`shutdown.drainSeconds`) | During the wait the pod serves as before, and the nodes have time to learn that it is leaving. Only then comes SIGTERM |
| Time to stop | `terminationGracePeriodSeconds`: the wait plus 20 s | The wait counts against it. What is left is for the requests in progress; after it the process is killed |
| A new pod first, then an old one away | `strategy.rollingUpdate`: `maxSurge: 1`, `maxUnavailable: 0` | Never fewer pods than before. The defaults (25 % each) round to the same with 2 pods, and to "two pods missing at a time" with 8 |

What was already there and is needed for this: a readiness probe that is true
only when the models are loaded and warmed up (a new pod gets traffic when it
can answer), and a process that finishes the requests in progress when it is
asked to stop (uvicorn does; its log shows `Shutting down` and `Finished
server process` 100 ms apart).

```bash
make loadtest RATE=60 DURATION=2m30s             # in one terminal
make deploy IMAGE_TAG=<another tag on the nodes>   # in a second one, 40 s later
kubectl --context kind-embedding -n embedding get pods --watch
```

Found by running it:

- The wait removed the lost requests: 42 in two rollouts before, 1 in two
  rollouts after, and no `connection refused` any more.
- The one request that was still lost got a `connection reset` in the second
  in which an old process stopped. The caller sent it on a connection it had
  kept open, at the moment the process closed that connection. Not fixed. A
  pod that knows it is leaving could answer with `Connection: close` during
  the wait, so that callers leave before it stops; the process does not
  learn of the wait today.
- Requests are still refused as busy during a rollout, and how many differs
  from run to run (91 to 295). In the last run the logs of all pods were
  kept: 40 of the 91 refusals fell into two seconds before the rollout began
  and into the stall of the laptop at second :16, the others into the
  seconds in which the connections of a stopping pod moved to the other
  pods. For up to a minute after a rollout the pod that became ready first
  holds more connections than the second one (39 against 15 requests per
  second in one run), until the connections have reached their age.
- A rollout with the wait takes about 40 s for two pods instead of about
  30 s: 13 s for a new pod to be ready, and 10 s of waiting for each old one.
- A release counts as "without downtime" here when no request is lost and
  the number of pods never falls. A request that is refused as busy is
  answered, with an instruction to try again; a caller that does is served.

Not done:

- A PodDisruptionBudget. A rollout is one way pods are removed; the drain of
  a node (an upgrade of the cluster) is another, and only the budget limits
  how many pods of the service that may take at once.
- The pods of a release on different nodes (`topologySpreadConstraints`).
  Two pods on one node are both gone when the node is.

### Model release and rollback under load

A new model version is the release that is most likely to be taken back: it
can load, answer fast and still answer worse. The way back is therefore
measured like the way forward. 60 requests per second to two pods, the
command given after 40 seconds; times are counted from the command.

| | `make deploy MODEL_VERSION=4` | `make rollback` | `make deploy MODEL_VERSION=99` (no such version) |
|---|---|---|---|
| Requests | 9,001 | 9,001 | 18,001 (5 minutes) |
| Got no HTTP answer | 0 | 0 | 0 |
| Refused as busy (503) | 196 | 128 | 166 |
| p95 of the answered requests | 163 ms | 117 ms | 101 ms |
| The command returned after | 26 s | 29 s | 181 s, with an error |
| First answer of the new version | 16 s | 15 s | never |
| Last answer of the old version on a new connection | 25 s | 26 s | |
| Both versions answered for | 9 s | 11 s | |
| Last old pod gone | 38 s | 38 s | |

Which version answered was asked about four times a second, each time on a
new connection (`GET /info` through the Service).

```bash
make promote                # "champion" -> the candidate version
make deploy                 # releases the version "champion" points to
make rollback               # back to the revision before
make model-version          # what the pods run, what the registry would release
make promote VERSION=3      # point "champion" back
```

**What a rollback is.** `helm rollback` does not undo anything. It adds a
revision with the content of the one before (`helm history` shows "Rollback
to 48") and the Deployment replaces the pods as in any rollout: same
strategy, same wait, same 26 to 29 seconds. Helm keeps the old revisions in
the cluster, so the command needs neither the registry nor this repository.
The pods it starts load their model from the registry like every pod.

**Two places say which model is released.** The alias `champion` in the
registry says what the next deploy releases; the Helm release says what runs.
A rollback changes only the second. Tried: with the pods back on version 3
and `champion` still on version 4, a `make deploy` for another reason
released version 4 again. `make rollback` therefore ends with
`make model-version`, which prints both numbers and, when they differ, the
command that points the alias back. In an incident the order is: roll back
first (it needs no decision and no other system), then the alias.

**Two versions answer at once.** For about 10 seconds a caller gets answers
from both versions, in no order. Every answer says which one gave it
(`classifier_version`). A version can only be released this way if callers
can live with both at the same time: same categories, same shape of the
answer. A caller on a connection it keeps open can reach an old pod a little
longer still, until that pod has finished its wait.

**A release that cannot start never reaches a caller.** With version 99 the
new pod exited at startup (`Model Version ... not found`) and was restarted
again and again (`CrashLoopBackOff`). It never became ready, so no old pod
was removed (`maxUnavailable: 0`) and all 1,513 probes were answered by
version 3. After the timeout of three minutes Helm put the release back
(`--rollback-on-failure`) and `make deploy` failed.

Found by running it:

- No request was lost in any of the three runs.
- Requests are refused as busy also when no pod is replaced: 166 in the
  five minutes of the failed release, about 83 per two and a half minutes.
  That is the share of the laptop (see "Load shedding") in the 196 and 128
  of the two rollouts.
- The rollback is not faster than the release. What limits both is the time
  a new pod needs to be ready, about 15 seconds here (start, load two
  models and the catalog, pass the startup probe).
- The failed release needed three minutes to be given up, the timeout of
  `helm upgrade --wait`. Nobody was affected in that time, but a pipeline
  waits that long for its answer.

Not done:

- A version that loads and answers worse passes every check here: the
  probes ask "can you answer", not "are the answers good". What would catch
  it: a comparison of the candidate with `champion` on the same test data
  before `make promote`, and a release to a small share of the traffic
  first (a canary), with its error rate, its response time and the
  categories it predicts compared with the old version's.
- A rollback that starts by itself when an alert fires (Argo Rollouts and
  Flagger do this with a canary).
- A check in `make deploy` that warns when it is about to release a version
  that was rolled back.

## AWS

Stage 4 moves the service from the laptop to AWS. What only works on a laptop
is replaced:

| On the laptop | On AWS |
|---|---|
| The cluster is made by kind | EKS, described with Terraform |
| The image is copied to the nodes (`make cluster-load`) | The nodes pull it from a registry (ECR) |
| The model artifacts come from the MLflow server on the laptop | The pods read them from a bucket (S3) |
| A pod needs no identity | A pod gets an AWS identity through its ServiceAccount (IRSA) |

The image, the chart, the alerts and the load test stay as they are. The
steps are ordered so that the cluster, the part that costs money by the hour,
is created last and deleted first.

### Terraform and its state

```bash
export AWS_PROFILE=<your profile>                  # credentials come from the environment
aws sso login                                      # if the profile uses SSO

terraform -chdir=infra/terraform/bootstrap init    # once per AWS account:
terraform -chdir=infra/terraform/bootstrap apply   #   the bucket for the state
make tf-init                                       # once per checkout
make tf-plan                                       # what would change; changes nothing
```

Terraform keeps a record of what it has created, the state: for every
resource in the files, the ID of the real thing in AWS and its attributes. A
plan is the difference between the files, the state and what AWS reports.
Without the state Terraform does not know that a bucket in the account is the
one from its files, and would try to create it again.

| Decision | Why |
|---|---|
| The state is an object in an S3 bucket, not a file on the laptop | A file on one laptop is gone with the laptop, and a second person or a pipeline cannot work with it |
| A lock object next to the state (`use_lockfile`) | Two runs at the same time would read the same state and write over each other's result. The second run finds the lock and stops |
| The bucket keeps old versions | Every write replaces the whole state. A state that was damaged can be taken back to the version before |
| Public access to the bucket is blocked | The state holds every attribute of every resource, a password included when a resource has one |
| The bucket has a configuration of its own (`infra/terraform/bootstrap`), with its state in a local file | The main configuration cannot create the bucket that its own state is in |
| The name of the bucket contains the account ID and is in no file | Bucket names are unique across all AWS accounts. `make tf-init` asks AWS for the account and passes the name to `terraform init` |
| `.terraform.lock.hcl` is in git, `.terraform/` is not | The lock file pins the version and the checksums of the provider, as `uv.lock` does for the Python packages. The folder holds the downloaded provider (about 740 MB) |
| Credentials come from the environment | No profile, key or account is written in the repository |
| Every resource carries the tags `Project` and `ManagedBy` | Set once on the provider. They say on the bill and in the console what a resource belongs to, and the last step uses them to find anything left behind |

Tried, with the bucket created (the `apply` of the bootstrap configuration:
3 resources, a few seconds):

| Tried | Result |
|---|---|
| The settings of the bucket, read back from AWS | Versioning `Enabled`, all four public access settings `true`, both tags, encryption `AES256` (the default of S3; there is no setting for it in the files) |
| A search for resources with the tag `Project` | Returns the bucket. The same search is the check of the last step |
| `make tf-init`, then `make tf-plan` | Backend `s3` configured; `No changes`. The bucket is still empty: a plan reads the state and writes nothing, and there is no state before the first apply |
| Three plans started at the same moment | One ran. Two stopped with `Error acquiring the state lock` (S3 answered `412 PreconditionFailed`); the message names who holds the lock, since when and for which operation |
| The bucket, listed about three times a second while they ran | The object `embedding-service/terraform.tfstate.tflock` was there in one sample of 40 and gone afterwards |

Found by running it:

- The lock is a conditional write: "create this object only if it does not
  exist". S3 decides, not the laptop, so it also holds between runs on
  different machines.
- A plan takes the lock as well, not only an apply. With `-lock-timeout=1m`
  a run waits for the lock instead of stopping at once.
- A run that is killed leaves its lock object behind, and every later run
  stops with the same error. `terraform force-unlock <ID>` removes it; the ID
  is in the error message. Not tried here.
- Versioning keeps every deleted lock object as an old version (273 bytes
  each; five after an evening of work). A bucket that is used for years needs
  a lifecycle rule that removes old versions of the lock, not of the state.

Not done:

- A role of its own for Terraform, with only the rights these files need.
  The runs here use the administrator role of the person who runs them.
- The state of the bootstrap configuration in the bucket as well. It is a
  local file; it describes one bucket.
- A pipeline that shows the plan on every pull request and applies after the
  merge, so that nobody applies from a laptop.

### Image registry

```bash
make tf-apply            # create the repository (Terraform asks first)
make image image-push    # build the image of this commit and push it
```

In the local cluster the image was copied to the nodes by hand
(`make cluster-load`). Nodes on AWS are created and replaced by AWS, and a
new node starts empty: it pulls the image by its name from a registry. ECR is
the registry of the AWS account; `infra/terraform/ecr.tf` creates one
repository in it, `embedding-service`.

The registry is part of an image's name:
`<account>.dkr.ecr.<region>.amazonaws.com/embedding-service:<tag>`.
`docker push` sends an image to the registry its name says, so
`make image-push` gives the local image that second name and pushes it.

| Decision | Why |
|---|---|
| Tags are immutable in the repository | A tag that can be overwritten lets two pods of "the same image" run different code (see [Image tags](#image-tags)). Locally the Makefile keeps the rule; here the registry refuses a second push of a tag |
| Only an image built from a commit is pushed | `make image-push` stops on a `-dirty-` tag. Such an image exists on one laptop only, and the registry is what the cluster runs |
| The address of the repository is an output of Terraform, read by the Makefile | Account and region are written nowhere a second time |
| docker signs in with a token made from the AWS credentials | There is no password of the registry to store or to leak. The token is valid for 12 hours and is piped to docker, never shown |
| Every pushed image is scanned | Known vulnerabilities in the packages of the operating system are reported by the registry |
| The image is pushed as the laptop built it, for `linux/arm64` | The nodes will be arm64 machines, so one build serves both. A cluster with x86_64 nodes needs a second build (`docker build --platform linux/amd64`) |
| `force_delete = true` | `terraform destroy` removes the repository with its images. In production: `false` |

Tried, with the repository created and the image of commit `540aa65` pushed:

| Tried | Result |
|---|---|
| The settings of the repository, read back from AWS | Tags `IMMUTABLE`, scan on push `true`, encryption `AES256` |
| What one push left in the repository | Three entries. The tag names an index; the index names the image for `linux/arm64` (0.59 GB compressed) and a small record of how the image was built (the provenance attestation that docker adds) |
| The scan | Finished 34 seconds after the push: 15 high, 11 medium and 3 low findings, all in packages of the operating system (openssl, glibc, util-linux, dpkg, shadow, libzstd). The result belongs to the `linux/arm64` image, not to the index the tag names |
| The same image pushed to the same tag again | Accepted: every layer `already exists`, the digest is the same. Nothing changes, so the rule is not broken |
| A different image pushed to the same tag | Refused: `The image tag '540aa65' already exists in the 'embedding-service' repository and cannot be overwritten because the tag is immutable.` |
| The same commit built a second time, pushed to the same tag | Refused as well. The second build has another digest (`92edea6…` instead of `d1c1599…`) |
| The repository after the two refused pushes | The tag still names the first build. Three manifests of the refused pushes are left without a tag |
| The state in the bucket after `make tf-apply` | One object, `embedding-service/terraform.tfstate`, 2 KB |

Found by running it:

- The same commit does not give the same image twice. The image for
  `linux/arm64` was identical in both builds (the registry already had it);
  what differed was the provenance record, and with it the index. A tag is
  therefore pushed once, by one build, and a pipeline that runs twice for one
  commit must take the existing image instead of building again.
- The registry compares content, not names: pushing the same bytes again is
  allowed, anything else under an existing tag is not.
- A refused push is not undone. Its layers and manifests are uploaded first
  and the tag is refused last, so they stay in the repository without a tag
  until a lifecycle rule or a person deletes them.
- The scan found nothing that the project's own tests could find: the
  findings are in the base image. The fix is a newer base image and a new
  build, and somebody has to read the result, since a scan stops nothing by
  itself.

Not done:

- A rule that deletes old images (a lifecycle policy). Every push stays and is
  paid for until the repository is deleted.
- A pipeline that builds and pushes. Here the image comes from a laptop.
- An image for both CPU architectures under one tag.
- A scan of the Python packages (the scan used here covers the operating
  system), and a signature on the image.

### Released models

```bash
make tf-apply                    # create the bucket (Terraform asks first)
make mlflow-ui                   # the registry, in another terminal
make publish                     # copy the champion version to the bucket
make serve-released VERSION=3    # the service, from the bucket, without a registry
```

In the local cluster a pod asked the MLflow server on the laptop for its
classifier and its catalog. A pod on AWS cannot reach a laptop, and it should
not need a registry to start at all: a registry that is down would then stop
every new pod, in the middle of a scale-out or a rollout.

So the registry stays where models are built, compared and promoted, and a
version that is released is copied out of it. `make publish` writes one
folder per version into a bucket (`infra/terraform/s3.tf`):

```
releases/product-category-classifier/3/
  release.json      The tags of the version; every file with its size and SHA-256
  classifier/       The model folder, as MLflow saved it
  catalog/          The vectors, the products and the manifest of the batch run
```

With `MODEL_STORE` set to the address of the bucket, the service reads the
folder of `MODEL_VERSION` at startup and never calls the registry. Without
it, it asks the registry as before.

| Decision | Why |
|---|---|
| The pods read a bucket, not a registry | Starting a pod depends on S3 alone. The registry can be down, upgraded or moved without an effect on the running service |
| One folder holds the classifier and the catalog it was trained on | They are released as one unit (see [Releasing a model version](#releasing-a-model-version)). A pod cannot combine the classifier of one version with the catalog of another |
| `release.json` is written last, and only if it does not exist | A folder that has it is complete: a publish that failed half way left no release. The write is conditional (`If-None-Match`), the mechanism of the Terraform state lock: of two publishes at the same moment, S3 lets one through |
| A version is published once | Publishing the same files again does nothing and succeeds, so a pipeline may run twice. Other files under an existing version are refused. The same rule as for image tags, kept here by the publish step |
| The service checks every file against `release.json` | A file that was changed in the bucket stops the start. No model is better than a model nobody released |
| The bucket has no alias; the pods need a version number | Which version runs is decided once, by the deploy, and is part of the release. A pod that starts next week gets the version of its release, not the champion of that day |
| The service and the publish step take their AWS credentials from the environment | A profile on the laptop, the role of the service account in a pod. The code is the same and holds no key |
| Versioning on the bucket, and no public access | A file that is overwritten or deleted by mistake can be brought back |

Tried before the bucket exists, with a folder on the laptop in place of S3
(the registry on another port, version 3, the champion):

| Tried | Result |
|---|---|
| Publish | 10 files, 32.6 MB: the vectors are 30.7 MB, the products 1.6 MB, the classifier 0.1 MB |
| Publish again | Nothing written, no error |
| The registry stopped, then the service started from the folder | Ready in 1.2 seconds. `/predict` answers exactly as the service that loaded from the registry; `/info` names the same version and the same catalog run |
| One byte added to `model.skops` in the folder | The service does not start: `classifier/model.skops does not match release.json` |
| Version 9, which was never published | The service does not start: `No release at s3://…/9: publish the version first` |
| `MODEL_STORE` without `MODEL_VERSION` | The service does not start: `MODEL_STORE is set, so MODEL_VERSION is required` |
| `terraform plan` | 3 to add: the bucket, its versioning, its public access block |
| The image with the AWS client in it (`boto3`) | Builds and imports; 0.06 GB larger |

Tried with the bucket created and version 3 published to it:

| Tried | Result |
|---|---|
| The settings of the bucket, read back from AWS | Versioning `Enabled`, all four public access settings `true`, encryption `AES256` |
| `make publish` | 10 files and `release.json`, 32.6 MB, 24 seconds from a home connection; 20 of them for the vectors |
| The registry stopped, then `make serve-released VERSION=3` | Ready after 20 seconds: classifier 3.0 s, catalog 15.8 s. `/info` names version 3, loaded by number |
| `/predict` of that service | The same answer, to the last digit, as the service that loaded from the registry |
| The release downloaded and verified three more times | 16.2, 12.4 and 12.9 seconds |
| A second `release.json` for version 3, written "only if absent" | Refused by S3: `412 PreconditionFailed`. The object still has one version |
| The service asked for version 4, which is registered but not published | Stops after 0.3 seconds: `No release at s3://…/4: publish the version first` |

Found by running it:

- From a laptop, almost all of the start is the download of the vectors: 31 MB
  from Frankfurt at 2 to 3 MB a second. A pod in the same region as the
  bucket has a much faster line; how long it takes there is measured when the
  service runs on the cluster. The startup probe of the chart gives a pod 60
  seconds.
- The download is part of every pod start, so it is part of how fast the
  service scales out. A catalog of gigabytes would need another answer: a
  volume that is filled once per node, or a search service of its own.
- A version that is not published fails fast and with a message that says
  what to do. In a rollout the new pod never gets ready, the old pods keep
  serving (`maxUnavailable: 0`), and `make deploy` takes the release back
  when its wait runs out.

Not done:

- A file upload cannot be made conditional on the whole release. Two
  publishes of one version with different files, started in the same second,
  would both upload before one is refused, and the folder would hold a mix.
  The reader then refuses it, and versioning has the old files. It needs two
  registries that disagree about a version number.
- Encryption with a key of our own (KMS). The bucket uses the encryption S3
  applies by default.
- A rule that removes releases nobody runs any more.
- The registry itself on AWS (a server, a database, its own bucket). Here it
  stays on the laptop, and the bucket holds only what was released.

### Cluster

```bash
make tf-plan           # 15 resources to add; read it before the next line
make tf-apply          # about 12 minutes; from here on the account is charged by the hour
make eks-kubeconfig    # the context "eks-embedding" for kubectl
kubectl --context eks-embedding get nodes
```

What the local cluster was made of, and what takes its place on AWS:

| In kind | On AWS (`infra/terraform/vpc.tf`, `eks.tf`) |
|---|---|
| The network of Docker | A VPC with two public subnets in two availability zones, and an internet gateway |
| The control-plane container | The EKS control plane: API server and etcd, run and patched by AWS, in an account of AWS |
| Two worker containers | A managed node group: two EC2 machines of this account, created from an image of AWS and replaced by AWS when one fails |
| Pod addresses of a network inside the node | Pod addresses of the VPC itself (the VPC CNI plugin): a pod is reachable in the VPC like a machine |
| A client certificate in `~/.kube/config` | No secret in the file. kubectl asks the AWS CLI for a token made from the current AWS credentials; EKS knows which AWS identities may do what ("access entries") |
| `kind load` | The node pulls from ECR, with the rights of its own role |

| Decision | Why |
|---|---|
| Kubernetes 1.37 | The version of the local cluster. In standard support until December 2027; a cluster on a version past that date costs 0.50 USD per hour for extended support on top |
| Nodes: 2 × `c7g.xlarge` (4 CPUs, 8 GiB, arm64) | The image is built for arm64. A pod asks for a whole CPU and the system pods of a node take part of one, so a node with 2 CPUs holds one pod of the service and a node with 4 holds three. Two nodes hold the five pods the autoscaler may ask for, the load generator and the monitoring |
| Not a burstable type (`t4g`) | A burstable machine is fast until its credits are used up and slow after. A load test on it measures the credits |
| On-demand, not Spot | Spot machines cost about a third and can be taken back with two minutes of warning. Wrong for a test whose numbers should mean something; right for stateless pods in production, with more than one machine type |
| Public subnets, no NAT gateway | A NAT gateway costs about as much per day as a node. The nodes have public addresses to reach ECR and S3; their security group lets in traffic from the cluster only |
| The API server is reachable from the internet | So that kubectl on a laptop reaches it. It answers only to AWS identities the cluster knows. `api_allowed_cidrs` can limit the addresses |
| Access through access entries (`authentication_mode = "API"`) | Who may use the cluster is kept in EKS, not in a ConfigMap inside the cluster that one wrong edit locks everybody out of |
| The node role may pull images and nothing more of ours | The right to read the model bucket goes to the pods of the service, not to everything that runs on a node (next step) |
| A fixed number of nodes | No Cluster Autoscaler and no Karpenter: the pod autoscaler adds pods, nothing adds machines |

What it costs, from the AWS price list for `eu-central-1` on the day it was
written (on-demand, without tax):

| | Per hour | Per day |
|---|---|---|
| EKS control plane | 0.1000 USD | 2.40 USD |
| 2 × `c7g.xlarge` | 0.3298 USD | 7.92 USD |
| 2 public IPv4 addresses | 0.0100 USD | 0.24 USD |
| 2 × 20 GiB disk (gp3) | 0.0052 USD | 0.13 USD |
| **Total** | **0.445 USD** | **10.68 USD** |

A third node adds 4.14 USD per day. The VPC, the subnets, the internet
gateway and the IAM roles cost nothing. The meter runs whether pods run or
not, and stops with `make tf-destroy`.

Tried, with the cluster created:

| Tried | Result |
|---|---|
| `make tf-apply` | 15 resources in about 10 minutes: the control plane 8 min 25 s, the node group 1 min 17 s |
| The cluster, read back from AWS | `ACTIVE`, version 1.37, authentication `API`, an OIDC issuer (used in the next step) |
| The nodes | Two, `Ready`, v1.37.3, arm64, Amazon Linux 2023, one in each zone. Each offers 3920m CPU, 6.6 GiB and 58 pod addresses |
| What runs before anything is deployed | `aws-node` (the VPC CNI) and `kube-proxy` on each node, two `coredns`. They ask for 150m CPU on one node and 350m on the other, so each node has room for three pods of the service |
| Pod addresses | `coredns` has 10.0.1.29 and 10.0.1.144: addresses of the subnet of its node, not of a network inside the node |
| The firewall of the nodes (their security group) | One inbound rule: everything from members of the same group. Nothing from the internet, although the nodes have public addresses |
| Who may use the cluster (access entries) | Three: the administrator role that created it, the service role of EKS, the role of the nodes |
| A pod asks the metadata service of its node for the node's credentials | Time-out. The same request from a pod on the node's own network (`hostNetwork: true`) is answered and names the role `embedding-service-eks-node` |

Found by running it:

- A pod cannot take the role of its node. The node image answers its
  metadata service only to callers one network hop away (hop limit 1), and a
  pod is two hops away. The right to read the model bucket therefore cannot
  come from the node role by accident, and it must not: every pod on the
  node, of every team, would have it. It goes to the pods of the service, by
  name (next step).
- The machines do not carry the `Project` tag. They are created by the node
  group, not by Terraform, and are tagged `eks:cluster-name`. The check of
  the last step has to look for both tags.
- The cluster is created with the upgrade policy `EXTENDED`: when version
  1.37 leaves standard support, the cluster stays on it and is charged for
  extended support. With `STANDARD` it would be upgraded instead. Not
  changed here: the cluster lives for two days.
- The three system components are installed once by EKS and then left alone
  ("self-managed"). Nobody upgrades them with the cluster. In production
  they are declared as EKS add-ons with a version.
- Both `coredns` pods were placed on the same node. With that node gone,
  names in the cluster do not resolve until they are started elsewhere.

Not done:

- Private subnets with a NAT gateway or VPC endpoints.
- A private API server, or one limited to known addresses.
- Machines that are added when pods do not fit (Karpenter).
- Logs of the control plane in CloudWatch, and encryption of Kubernetes
  secrets with a key of our own.
- More than one node group (the load generator runs next to the service it
  measures, as it did locally).

### Pod identity

```bash
make tf-apply    # 3 resources: the OIDC provider, a role, its policy (no cost)
```

A pod of the service has to read the model bucket. A key in a Secret would
be a password that never expires, can be copied, and has to be rotated by
somebody. The node role would give the right to every pod on the node, and
pods cannot reach it anyway (see [Cluster](#cluster)). What is left is to
give the right to the identity the pod already has in Kubernetes: its
service account ("IAM roles for service accounts", IRSA).

How a pod gets from a service account to S3:

1. The chart creates the service account `embedding-service` with an
   annotation that names an IAM role (`templates/serviceaccount.yaml`).
2. When a pod of that account is created, EKS adds two things to it: a token
   signed by the cluster that says "namespace `embedding`, service account
   `embedding-service`, meant for AWS", valid for a day and renewed by the
   kubelet, and the name of the role.
3. The AWS client in the service sends the token to AWS and asks for the role
   (`AssumeRoleWithWebIdentity`).
4. AWS checks the signature against the public keys the cluster publishes
   (IAM was told to trust this cluster: the OIDC provider), and checks the
   token against the conditions written on the role (which service account,
   which namespace).
5. AWS answers with credentials of the role that are valid for an hour. The
   client renews them by itself.

The code of the service did not change for this: `boto3` looks for
credentials in the environment, and finds a profile on a laptop and a token
in a pod.

| Decision | Why |
|---|---|
| A role for the service alone (`infra/terraform/irsa.tf`) | The right is given to one workload. Another pod on the same node has nothing |
| The role names one service account in one namespace (`sub`) | Without that condition every pod of the cluster could take the role |
| The role may read `releases/*` in one bucket | It cannot write or delete a release, and reads no other bucket. A pod that is taken over cannot change what the next pod loads |
| The role may list the bucket | Not needed to read. With it S3 answers "no such file" for a version that was not published; without it the answer is "access denied", which points the person on call at IAM instead of at the missing publish |
| The pods have a service account of their own, also locally | An identity that nothing else shares. Locally it carries no annotation and no rights |
| `automountServiceAccountToken: false` stays | The token for the Kubernetes API is still not in the pod. The token for AWS is a different one, with another audience |
| IRSA, not EKS Pod Identity | Pod Identity is the newer way and needs an agent on every node instead of an OIDC provider. IRSA is what most existing clusters use, and its parts can be read one by one |

Tried in the cluster, with four short pods that each run the AWS command
line as another identity:

| The pod runs as | Asks for the role | Result |
|---|---|---|
| `embedding-service` in the namespace `embedding` (the service account of the chart) | yes, set up by EKS | It is the role `embedding-service-model-reader`. Reads `release.json` of version 3 (2140 bytes). Version 4, which was not published: "404 … does not exist". Writing a file: `AccessDenied`. Listing the buckets of the account: `AccessDenied` |
| `default` in the same namespace | no | "Unable to locate credentials": nothing was given to it, and the node role is out of reach |
| `default` in the same namespace, with a token for AWS and the name of the role written into the pod by hand | yes | `AccessDenied` on `AssumeRoleWithWebIdentity`: the token says `system:serviceaccount:embedding:default`, the role asks for another name |
| `embedding-service` in another namespace, with the same annotation | yes, set up by EKS | `AccessDenied` on `AssumeRoleWithWebIdentity`: the token says `system:serviceaccount:irsa-test:embedding-service` |

Found by running it:

- The annotation is a request, not a right. Anybody who may create a service
  account can write the role's name on it, and EKS then sets the pod up to
  ask for the role. Whether the role is given is decided in IAM, by the
  trust policy, and nowhere in the cluster.
- EKS adds four variables to the pod (`AWS_ROLE_ARN`,
  `AWS_WEB_IDENTITY_TOKEN_FILE`, `AWS_REGION`, `AWS_STS_REGIONAL_ENDPOINTS`)
  and one file, the token. The token names its audience (`sts.amazonaws.com`)
  and its service account, and is valid for 24 hours.
- The token for the Kubernetes API is not in any of the pods:
  `automountServiceAccountToken: false` and the token for AWS do not get in
  each other's way.
- With the right to list the bucket, a version that was not published is
  reported as missing (404), not as forbidden.

Not done:

- Limits on the bucket side (a bucket policy that names the role), as a
  second lock next to the policy of the role.
- A condition on where the request comes from (the VPC), which needs a VPC
  endpoint for S3.

### Deploy on AWS

```bash
make deploy ON=aws IMAGE_TAG=3bdad49 MODEL_VERSION=3
```

The cluster targets of the Makefile (`deploy`, `rollback`, `forward`,
`loadtest`, ...) go to the local cluster unless `ON=aws` is given. The chart
is the same for both. What differs is where three things come from, and that
is three values:

| | Local cluster (kind) | AWS (EKS) |
|---|---|---|
| The image | copied to the nodes (`make cluster-load`) | pulled from ECR by the node, with the role of the node (`image.repository`) |
| The model | the registry on the laptop, by the name `mlflow` | the folder of the version in S3 (`model.store`) |
| The identity of the pods | a service account without rights | the same service account, with the name of an IAM role (`serviceAccount.roleArn`) |
| kubectl context | `kind-embedding` | `eks-embedding` |

On AWS all three values are outputs of Terraform, read at deploy time.
Nothing about the account is in the chart or in this repository.

| Decision | Why |
|---|---|
| One chart, differences in values | A template that is only used on AWS is a template that is never tested locally. What was tried on the laptop is what runs in the cloud |
| `ON=aws` on the same targets, not a second set of targets | A second `deploy-aws` would drift from the first. The switch changes the context and adds three values |
| The context is named in every command | `aws eks update-kubeconfig` made the cluster on AWS the current context. A `make deploy` without `ON=aws` still goes to the local cluster |
| The image tag and the model version are named | The deploy of a commit needs its image in ECR and its model version in S3; both were put there by an earlier step (`make image-push`, `make publish`) |
| No address from the internet | The Service stays inside the cluster and is reached with `make forward ON=aws`. A load balancer costs money per hour and puts an endpoint without authentication on the internet |

Checked before the first deploy: a server-side dry run of the release against
the cluster (`helm upgrade --install --dry-run=server`) renders the image
from ECR, the bucket and the role, and is accepted.

Tried, with the release installed:

| Tried | Result |
|---|---|
| `make deploy ON=aws IMAGE_TAG=3bdad49 MODEL_VERSION=3`, the first install | Two pods, one on each node, ready 28 s after they were created: 19 s to pull the image (610 MB, from ECR in the same region), 6 s until Python has started, 2 s to load the models, then the next probe |
| The same start, part by part, on the laptop and in the pod | Classifier from S3: 3.0 s and 1.2 s. Catalog from S3 (31 MB): 15.8 s and 0.5 s. The bucket is in the region of the cluster; the 60 s of the startup probe are far away |
| What the pods were given | `MODEL_STORE` and `MODEL_VERSION` from the chart; four `AWS_` variables and the token volume from EKS; no token for the Kubernetes API |
| `/info` through `make forward` | Version 3, `loaded_from_alias: null`, the commit and the data checksum of the training run |
| `/predict`, the product of the check on the laptop | "Trousers" 0.9594288, on the laptop 0.9594291: the same answer up to the last digit a 32-bit number holds, on another processor |
| 20 calls through the tunnel | 186 ms median, of which the service needs under 20 ms: the rest is the way from the laptop to Frankfurt and through the API server. All calls reached the same pod |
| `make deploy ON=aws IMAGE_TAG=abc1234 ...`, a tag that is not in ECR | One new pod, `ErrImagePull` and `ImagePullBackOff` in turn. After 3 minutes Helm gives up ("Updated: 1/2 … context deadline exceeded") and rolls back. The two running pods stayed ready the whole time and were not restarted |

Found by running it:

- A deploy that cannot work costs nothing but time. `maxUnavailable: 0`
  keeps the old pods until a new one is ready, and a pod whose image cannot
  be pulled never is. The price is 3 minutes of waiting for an answer that
  ECR could give in a second; a check of the tag before the deploy is not
  done.
- An object of the release must be changed by Helm alone. The service
  account had been created with `kubectl apply` for the test of the role
  before the first install. Helm took it over, and the first upgrade failed
  after 13 s: "conflict with kubectl-client-side-apply …
  .metadata.labels.app.kubernetes.io/version". Kubernetes records who set
  each field of an object (`kubectl get … --show-managed-fields`), and Helm 4
  applies on the server, where a second owner of a field it wants to change
  is an error, not something to overwrite. Removing the record of the other
  owner from the object fixed it; Helm rolled back by itself both times.
- `make forward` is a tunnel to one pod, not to the Service: it does not
  spread the calls. Load is sent from inside the cluster (`make loadtest`).

### Metrics, load and scaling on AWS

```bash
make metrics-server ON=aws    # the source of "CPU per pod now" for the autoscaler
make monitoring ON=aws        # Prometheus and Grafana, namespace "monitoring"
make deploy ON=aws IMAGE_TAG=3bdad49 MODEL_VERSION=3   # adds ServiceMonitor, alerts and autoscaler to the release
make loadtest ON=aws RATE=20
```

The targets and the files are the ones of the local cluster (see
[Autoscaling](#autoscaling) and the load tests above). What a new cluster
does not have is the same in both: EKS installs neither metrics-server nor
anything that scrapes metrics, and `make deploy` adds the autoscaler and the
ServiceMonitor to the release only when the cluster can serve them.

| | Local cluster (kind) | AWS (EKS) |
|---|---|---|
| metrics-server | told not to check the kubelets' certificates (`k8s/metrics-server-values.yaml`) | the chart as it is: the kubelets' certificates are signed by the cluster and are checked |
| Prometheus and Grafana | `k8s/monitoring-values.yaml` | the same file |
| The load generator | a Job in the cluster, 1 CPU | the same Job; it takes a CPU from the nodes that serve |
| More pods than the nodes hold | cannot happen with 5 pods on a laptop with room | the autoscaler adds pods, nothing adds nodes: no Cluster Autoscaler or Karpenter is installed |

Tried, with all of it installed:

| Tried | Result |
|---|---|
| `make metrics-server ON=aws` | The metrics API is available; `kubectl top` shows nodes and pods. No `--kubelet-insecure-tls` among its arguments |
| `make monitoring ON=aws` | Four pods running; Prometheus scrapes six targets, all up, among them the two pods of the service |
| The deploy repeated with the same image and model version | Revision 8 adds the autoscaler, the ServiceMonitor and the alerts. The pod template did not change, so there was no rollout. One pod was stopped all the same and replaced 10 s later: the switch to the autoscaler, as in the local cluster (see [Autoscaling](#autoscaling)) |
| `make loadtest ON=aws RATE=20`, 1 minute | 1201 requests, none failed, p95 33 ms, half of them on each pod |
| CPU for that traffic, from Prometheus | 0.57 CPU for 19.3 requests per second: about 30 ms of CPU per request. On the laptop it was about 15 ms |

The ramp, `make loadtest-ramp ON=aws PEAK=100 RAMP=3m HOLD=3m`: from 20 to
100 requests per second in 3 minutes, 100 for 3 minutes, and down. Two pods
are full at about 68.

| Seconds into the run | Requests per second | Pods ready | CPU per pod | p95 in the service | Refused per second |
|---|---|---|---|---|---|
| 30 | 20 | 2 | 0.23 | 48 ms | 0 |
| 120 | 56 | 2 | 0.74 | 170 ms | 0 |
| 122 | | the autoscaler asks for 3 | | | |
| 180 | 77 | 3 | 0.74 | 165 ms | 0 |
| 197 | | the autoscaler asks for 4 | | | |
| 210 | 95 | 3 | 0.90 | 329 ms | 1.4 |
| 270 | 102 | 4 | 0.71 | 217 ms | 0 |
| 333 | | the autoscaler asks for 5 | | | |
| 390 | 97 | 5 | 0.52 | 209 ms | 0.1 |

| | Result |
|---|---|
| The run as k6 saw it | 31,799 requests, 135 refused (0.42 %, all with 503: the queue of a pod was full), p95 176 ms. Both objectives kept |
| From the decision to a ready pod | About 10 s each time: the image is on both nodes |
| Where the five pods are | Two on one node, next to the load generator, three on the other. The nodes are at 3300m and 3550m of 3920m: a sixth pod would not fit on either |

Found by running it:

- The autoscaler kept the objectives, with little to spare. The refused
  requests and the one bad half minute (p95 329 ms) are the time between
  "the pods are full" and "the next pod is ready"; the ramp is as steep as
  the autoscaler can follow from two pods.
- The same share of the CPU is not the same wait. At about 70 % a pod
  answered with a p95 near 220 ms here; on the laptop the p95 stayed under
  50 ms up to 65 %. A request that takes twice as long makes the ones behind
  it wait twice as long. The target of 65 % was chosen on the laptop; on
  these nodes it leaves 30 ms to the objective of 250 ms, and a lower target
  or a faster machine would be the next thing to try.
- With four pods at 0.69 to 0.71 CPU the autoscaler did not move for a
  minute: it leaves alone what is within a tenth of its target (65 % times
  1.1 is 71.5 %).
- The room on the nodes is used up by exactly this test: five pods and the
  load generator. A rollout in that moment, which starts one more pod first,
  would wait for room that nothing creates.
- The numbers of the laptop do not carry over, the method does. A core of
  the node (Graviton 3) does this work at half the speed of a core of the
  laptop. A pod is full at about 34 requests per second instead of 70, and
  reaches the autoscaler's target of 65 % at about 22 instead of 45. The
  target itself, a share of the CPU, needs no change; every number that was
  derived from requests per second has to be measured again where the
  service runs.
- The order of installation matters once. The service was installed before
  metrics-server, so the autoscaler was switched on by a later deploy, and
  that switch stops a pod. In a cluster that is built platform first, the
  first install of the service already has the autoscaler.

Not done:

- metrics-server as an EKS add-on declared in Terraform, which is how a
  cluster that lives longer than two days gets it.
- A volume for Prometheus: its data is lost with its pod.
- Nodes of their own for the load generator and for monitoring.

### Rollouts on AWS

A model version reaches the pods in two steps: `make publish` copies its
files to S3, `make deploy MODEL_VERSION=...` writes its number into the
release. The image goes the same way (`make image-push`, then
`make deploy IMAGE_TAG=...`). Two steps make a new mistake possible: the
second without the first.

Version 4 deployed without being published, with two pods of version 3
running:

| | Result |
|---|---|
| The new pod | Started 5 times in 3 minutes and ended each time with exit code 3: `CrashLoopBackOff`. The image was there, so each start took a second, and the wait between two starts doubled |
| The two pods of version 3 | Ready the whole time, no restart |
| Helm | "Updated: 1/2 ... context deadline exceeded" after 3 minutes; revision 9 `failed`, revision 10 "Rollback to 8" |
| Alerts | `EmbeddingServiceRestarting` fired within a minute |
| The reason, afterwards | Not in the cluster any more. The rollback deleted the pod, and its log went with it |

Version 4 published and deployed while 30 requests per second arrive
(`make loadtest ON=aws RATE=30 DURATION=4m`):

| | Result |
|---|---|
| `make publish VERSION=4` | 10 files, 32.6 MB, next to version 3 in the bucket |
| The check before the deploy | "version 4 is published: 10 files", then the deploy goes on |
| The rollout | 20 s from the first new pod to the last old pod being told to stop: each new pod ready after 11 s and 9 s (the image is on the nodes, the model comes from S3 in 2 s) |
| The traffic, as k6 saw it | 7201 requests, none failed, p95 33 ms, the slowest 57 ms |
| Who answered | Version 3 until 10:25:45, both for less than half a minute, version 4 alone from 10:26:15 (requests per model version, from Prometheus) |
| Helm | Revision 11, "Upgrade complete" |

Back to version 3 with `make rollback ON=aws`:

| | Result |
|---|---|
| Helm | Revision 12, "Rollback to 10": a new revision with the content of the last good one. The history keeps the way there and back |
| The pods | Two pods of version 3 after 23 s, replaced one after the other like in a rollout. The ReplicaSet of version 3 was used again, not a new one |
| The model | Read from S3 again in 1.1 s: the folder of version 3 was never touched |
| S3 | Versions 3 and 4, as before |
| The registry | Was not running, and was not needed. The target says so: "The registry does not answer ..., so champion is not known" |

Found by running it:

- A rollback needs nothing but the cluster and the bucket. Helm keeps the
  old revisions in the cluster and the old version stays in S3, so the way
  back does not depend on the registry, on this repository or on a build.
  That is what publishing a version once and never changing it is for.
- A rollback changes where the pods point, not what exists. Version 4 is
  still published, and a `make deploy` that asks the registry for
  "champion" would release whatever it points to. After a rollback the
  alias is set back too (`make promote VERSION=3`), or the next deploy
  undoes the rollback.
- A model is rolled out like code, and as safely: a new pod is counted only
  when it has loaded its model and answered a warm-up request, an old pod
  is told to stop only then, and it keeps answering for 10 s more while the
  Service stops sending to it. Nothing of this is new on AWS; it is the
  chart of the local cluster.
- For half a minute two model versions answer. Two requests for the same
  product can get different answers in that time. For a classifier that is
  acceptable; where it is not, the versions are run side by side under
  separate names and the traffic is switched at once.
- The state of the pod says where to look. `ImagePullBackOff` (a tag that is
  not in ECR): the container never started, the answer is in the events of
  the pod. `CrashLoopBackOff` (a model that is not in S3): the container
  started and ended, the answer is in its log
  (`kubectl logs --previous`).
- The log has to be read while the pod is there. The rollback that protects
  the service removes the only place that says what went wrong. Logs are
  not collected in this cluster; in production they are sent out of the pod
  (CloudWatch, Loki) and outlive it.
- Both mistakes are now caught before the deploy. `make deploy ON=aws` asks
  ECR for the tag and S3 for `release.json` of the version first and stops
  with what to run instead: after 16 s for the model and 13 s for the image
  (most of it reading the outputs of Terraform), against 3 minutes of
  waiting. The protection in the cluster stays; the
  check only gives the answer earlier and in plain words.

### Taking it down

The cluster costs 0.445 USD per hour whether it answers requests or not, so
it lives for the experiments and goes the same day. Three steps, in this
order:

```bash
make undeploy ON=aws    # the releases, while the cluster can still clean up after itself
make tf-destroy         # the 22 resources of the main configuration; asks before it does
make aws-leftovers      # asks AWS, not Terraform, what is left
```

| | What happens to it |
|---|---|
| Cluster, nodes, network, the three roles, the OIDC provider | Deleted |
| Model bucket and image repository | Deleted with their content (`force_destroy`, `force_delete`). Both are filled again from this repository: `make publish`, `make image-push` |
| Bucket of the Terraform state | Stays. It belongs to `infra/terraform/bootstrap`, holds one small file and is what makes the next `make tf-apply` possible |
| Registry, images and the local cluster on the laptop | Untouched |

Decisions:

| Decision | Why |
|---|---|
| The releases are removed before the cluster | Terraform deletes what Terraform created. A Service of type LoadBalancer or a volume claim makes the *cluster* create a load balancer or a disk in AWS. Deleting the cluster does not delete those: they keep costing money, and a load balancer in the VPC keeps Terraform from deleting the VPC. Removed while the cluster lives, they are taken back by the controller that created them |
| A check that asks AWS | "Destroy complete" says the state file is empty, not that the account is. `infra/aws-leftovers.sh` looks by name, by the tags `Project` and `eks:cluster-name`, and at what still sits in the VPC |
| Everything in one go, storage included | A stage that is over should cost nothing and leave nothing to remember. What is lost can be produced again by two commands |

Checked before the destroy:

| | Result |
|---|---|
| Services of type LoadBalancer, volumes, load balancers in the VPC | None. This chart reaches the service through a tunnel and stores nothing, so here the first step is a habit, not a rescue |
| `terraform plan -destroy` | 22 to destroy, nothing else |
| `make aws-leftovers` with everything up | 17 resources found by name, tag and network: the cluster, the repository, three roles, the OIDC provider, the model bucket, two nodes, the VPC with six network interfaces and the security group EKS created |
| The nodes and the `Project` tag | The nodes do not carry it: EKS starts them, not Terraform. A check by that tag alone would call the account clean with two instances running. They are found by `eks:cluster-name` |

Taken down on 2026-12-10:

| | Result |
|---|---|
| `make tf-destroy` | "Destroy complete! Resources: 22 destroyed", about 11 minutes: the node group 8 min 13 s, the control plane 2 min 19 s, the network a second |
| The internet gateway | 6 min 34 s for a resource that is created in a second: it cannot be taken off the VPC while a node with a public address is in it, so it waited for the nodes |
| `make aws-leftovers` | "Nothing else is left", with the state bucket named as kept on purpose |
| Looked for beyond the script, in the whole region | No volume, snapshot, network interface, load balancer, NAT gateway, Elastic IP, log group, repository, cluster or VPC of the project |
| Terraform state | Empty |
| How long the cluster lived | 2 h 18 min (CloudTrail: created 11:36, deleted 13:55 local time); the nodes about 2 h |
| What it cost | About 0.95 USD by the prices of the "Cost" section (0.23 for the control plane, the rest for the two nodes and their disks and addresses). Cost Explorer shows the billed figure within a day |

Found by running it:

- The order of a destroy is the order of the dependencies, backwards, and
  the slow part is waiting. Terraform started the node group and the
  internet gateway together; the gateway could only go when the nodes had.
  Nothing had to be told to it: `depends_on` and the references between the
  resources are enough.
- A check can be wrong in both directions. Asked by tag alone, the tagging
  API still listed the two nodes an hour after they were gone, and a check
  by the `Project` tag alone would never have seen them while they ran.
  The script asks each service for what exists now.
- "Nothing is left" is not "nothing is billed". The script looks in one
  region for what it knows by name, tag or network. It does not see another
  region, what was already used today, or the few bytes of the state
  bucket. The bill is the last check, and it arrives a day late.
- What stays on the laptop: the context `eks-embedding` in `~/.kube/config`
  now points to a cluster that does not exist
  (`kubectl config delete-context eks-embedding`), and the images tagged
  for the deleted repository.

## Databricks

Until here every part was built by hand: the data is a file, the pipeline runs
with `make` on a laptop, MLflow is a server on the laptop. A team shares these
through a platform. This part runs the same pipeline on Databricks, to see what
the platform takes over and what it costs in control.

| Built by hand | On Databricks |
| --- | --- |
| `data/products.parquet` and its manifest | A Delta table in Unity Catalog; its history holds the versions |
| `make embed` on the laptop | A job task on serverless compute |
| The MLflow server on the laptop | Managed MLflow; the registry is in Unity Catalog |
| `make publish` copies a version to S3 | Not needed: registered models already sit in cloud storage |
| The order of Makefile targets | A job with dependent tasks |
| Terraform and Helm | A bundle (`databricks.yml`) |
| The FastAPI service on EKS | A Model Serving endpoint, or the same service reading from Unity Catalog |

It runs on Databricks Free Edition, which costs nothing and is for
non-commercial use. What the documentation says about it (read on 2026-12-10):

| | |
| --- | --- |
| Compute | Serverless only; no cluster settings |
| Jobs | At most 5 concurrent job tasks |
| Quota | No bill; when the daily quota is used up, compute stops until the next day. Data stays |
| Internet from compute | Limited to "trusted domains"; the list is not published |
| Account | One workspace, one metastore; no account console, no private networking |

Free Edition does not show classic compute: clusters in the customer's own AWS
account, instance profiles, cluster policies, a workspace created with
Terraform.

### Setup

The Databricks CLI, installed with Homebrew (Homebrew 6 and later ask to trust
a tap first):

```bash
brew tap databricks/tap
brew trust databricks/tap
brew install databricks
```

Sign in once. The command opens `login.databricks.com` in the browser, finds
the workspace of the account and stores a profile named `embedding-service` in
`~/.databrickscfg`.

```bash
databricks auth login --profile embedding-service
```

The file holds the workspace URL and the sign-in method, not a token
(`auth_storage = secure`: the token is in the macOS Keychain, lives for an hour
and is renewed in the background). The same idea as `aws sso login`: no
long-lived secret on disk.

An empty Free Edition workspace has three catalogs (`system`, `samples`,
`workspace`), the schema `workspace.default`, one stopped SQL warehouse
(2X-Small) and nothing else: no jobs, experiments, volumes or models.

```bash
databricks auth profiles
databricks catalogs list --profile embedding-service
```

### Product table

On the laptop the products are a file, and which data it holds is written in a
second file next to it (`products.manifest.json`). Nobody else sees either. In
Unity Catalog the same data is a Delta table with a name everybody uses,
`workspace.embedding_service.products`: parquet files plus a transaction log.
Every change is one commit in the log and gives the table a new version, so the
history says what changed and when, and an old version can still be read.

```bash
make dbx-products   # data/products.parquet -> the table
make dbx-sql Q="SELECT version, timestamp, operation FROM (DESCRIBE HISTORY workspace.embedding_service.products)"
```

What `make dbx-products` does:

| Step | Why |
| --- | --- |
| Creates the schema and a managed volume `landing`, if missing | A volume holds files under the same names and permissions as tables |
| Uploads the file to `/Volumes/workspace/embedding_service/landing/products/<hash>/` | The content hash is part of the path: a file is never overwritten by another |
| `CREATE OR REPLACE TABLE ... TBLPROPERTIES (...) AS SELECT ...` | One commit holds the rows, the content hash and the dataset revision, so they cannot disagree. A reader sees the old version or the new one, never half of each |
| Counts the rows and compares with the manifest | A load that lost rows fails instead of passing quietly |
| Same hash and same row count already there: stops | A second run adds no version, as `terraform apply` with nothing to change |

The names are in `params.yaml` (`databricks:`). Which workspace is used comes
from the CLI profile (`DATABRICKS_PROFILE`, default `embedding-service`).

Checked before the first load, with statements that change nothing:

| Check | Result |
| --- | --- |
| A `SELECT` through the SDK and the profile, warehouse stopped | Answer after 11.7 s; the warehouse starts by itself |
| `EXPLAIN` of the `CREATE OR REPLACE TABLE` statement | Plan `AtomicReplaceTableAsSelect`: the replacement is one atomic step |
| `SELECT *` from `read_files(...)` on a parquet file | Adds a column `_rescued_data`; the load names the columns of the manifest instead |
| History of `samples.nyctaxi.trips` | 640 versions, each a `CREATE OR REPLACE TABLE AS SELECT`: the same pattern, run again and again |

Loaded on 2026-12-10:

| | |
| --- | --- |
| First `make dbx-products` | "is at version 0: 20000 rows, content 2a29a05c8a46" |
| Second `make dbx-products` | "already holds this content: no new version"; the history still has one row |
| The table | Managed, Delta, six `STRING` columns, the comment and both properties (content hash, dataset revision) |
| The file in the volume | 1,644,448 bytes, the size of the local file |
| The table's own file | One parquet file of 882,628 bytes: Delta wrote it again, compressed with zstd |
| Where the files are | An S3 path chosen by Unity Catalog (a managed table): nobody types it |

Found:

- **The platform adds work nobody asked for.** The write also collected
  statistics (row count, distinct values and lengths per column) and turned on
  deletion vectors, row tracking and automatic clustering.
- **Statistics are estimates.** They say 19,695 distinct `product_id`s;
  `count(DISTINCT product_id)` says 20,000. They are for the query planner,
  not for checks.
- **The properties are readable without SQL.** `databricks tables get` shows
  the content hash, so a pipeline can ask "is this the data I expect" without
  starting a warehouse.

A mistake and its repair, to see what the history is for. Somebody deletes a
whole department:

```bash
make dbx-sql Q="DELETE FROM workspace.embedding_service.products WHERE department = 'Sport'"
make dbx-sql Q="SELECT count(*) FROM workspace.embedding_service.products VERSION AS OF 0"
make dbx-sql Q="RESTORE TABLE workspace.embedding_service.products TO VERSION AS OF 0"
```

| Version | Operation | What it did |
| --- | --- | --- |
| 0 | `CREATE OR REPLACE TABLE AS SELECT` | 20,000 rows |
| 1 | `DELETE` | 653 rows gone, 19,347 left; no file written or removed, one deletion vector added; 2.4 s |
| 2 | `RESTORE` | 20,000 rows again, 32 s after the delete |

Found:

- **A restore is a new version, not an undo.** The history has three rows.
  Version 1 can still be read (19,347 rows), and the history keeps the
  predicate of the delete (`department = Sport`): what went wrong stays on
  record. The same as `helm rollback`, which added a revision.
- **Neither step copied data.** The delete marked 653 rows of the one file as
  deleted (a deletion vector); the restore pointed the table back at the file
  without the mark. Both sizes in the restore's answer are 882,628 bytes.
- **Old and new are readable at the same moment.** One statement counted the
  current table and version 0 side by side. This is why a reader never sees
  half a change: it reads the files of one version.
- **After the restore the load step has nothing to do.** `make dbx-products`
  says "no new version": the content hash came back with the version.
- **Time travel is not a backup.** Files that no version in the retention
  period needs are removed by `VACUUM` (the default is 7 days), and the files
  live in the same storage as the table.

### Serverless compute

The embedding job ran on the laptop because the data was there. Now the data
is a table in the workspace, so the code goes to the data: it runs as a task on
serverless compute, machines that Databricks starts for the run and stops
after it.

For the service we built the image, so we knew what was in it. Here there is no
image of ours. Python and the libraries come from a numbered *environment*
(`environment_version` in `params.yaml`, pinned as a base image is pinned), and
anything else is installed on top before the task starts. The documentation
lists environment 6 with Python 3.12.3, numpy 2.3.4 and pandas 2.3.3: older
than what `pyproject.toml` asks for (numpy 2.5, pandas 3.1), and without torch.
And a task can only download a model if the network lets it out.

So before the job is moved, a probe measures what a task gets:

```bash
make dbx-probe   # runs jobs/probe.py once on serverless compute
```

`jobs/probe.py` uses the standard library only. It reports the machine (CPUs,
memory), the versions of the libraries the pipeline needs, whether PyPI,
Hugging Face and the PyTorch index answer, and how long the product table
takes to read through Spark. It is a one-time run: no job is created and
nothing is scheduled. The result is kept in `artifacts/databricks/probe.json`.

Measured on 2026-12-10 (environment 6):

| | |
| --- | --- |
| The run | Succeeded: 0 s in the queue, 3 s until the machine was ready, 26 s running |
| Machine | Linux on aarch64 (ARM), 4 CPUs, 15.3 GB memory, 62 GB free in `/tmp`, no container limit on CPU or memory |
| Python | 3.12.3, the minor version `pyproject.toml` asks for |
| Installed, older than our lock file | numpy 2.3.4 (ours 2.5.5), pandas 2.3.3 (3.1.2), pyarrow 21.0.0 (26.0.1), scikit-learn 1.7.2 (1.9.1), mlflow-skinny 3.12.0 (3.18.0), databricks-sdk 0.122.0 (0.172.0) |
| Not installed | torch, sentence-transformers, transformers, huggingface-hub, the full mlflow |
| Network | All seven hosts answered: pypi.org, files.pythonhosted.org, download.pytorch.org, huggingface.co (the API, and the model file from its CDN), github.com, example.com. No proxy, no package index of the workspace |
| Product table | 20,000 rows through Spark 4.2.0 into pandas in 13.4 s |

Found:

- **Serverless really starts in seconds.** Three seconds from the request to a
  machine; an EKS node took minutes.
- **The documentation was right about the libraries, and that is the
  problem.** Installing this package as it is would pull numpy 2.5 and pandas
  3.1 over the versions the platform's Spark client was tested with. The job
  must add only what is missing (sentence-transformers and torch, at the
  versions of the lock file) and take the rest from the environment.
- **The restriction to "trusted domains" did not show.** Every host answered,
  `example.com` included. That is true for these seven hosts on this day, not
  a promise.
- **The machine is ARM.** A wheel with compiled code must exist for
  `linux/aarch64`. torch has one, but the build on PyPI brings the GPU
  libraries on ARM as well (checked by resolving for that platform), so the
  job takes the CPU-only build from the PyTorch index, as the Docker image
  does.
- **The vectors will come from other library versions than the service
  uses.** Same model commit, different numpy and another machine: whether the
  vectors still match is something to measure, not to assume.

### Embedding job

The second step of the pipeline, as a task on serverless compute. It reads the
product table, makes one vector per product and writes them to a second table,
`workspace.embedding_service.product_embeddings`.

```bash
make dbx-embed    # copies the source to the workspace, runs jobs/embed_products.py once
make dbx-parity   # compares the vectors with the ones "make embed" made on the laptop
```

**Dependencies.** In the image the whole environment is ours. Here the
platform's libraries live in it too, tested against each other. Resolving for
the platform (Linux aarch64, Python 3.12) on the laptop, before any run:

| What is installed on top | Result |
| --- | --- |
| Only what is missing, the platform's versions kept | Resolves; numpy 2.3.4 and scikit-learn 1.7.2 stay |
| This package with its dependencies, the platform's versions kept | No solution: `scikit-learn>=1.9.1` against `==1.7.2` |
| This package with its dependencies, free | Resolves, and puts numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1 and scikit-learn 1.10.0 over the platform's |
| `torch==2.15.0` from PyPI | Brings the GPU libraries (`nvidia-*`) on ARM as well |
| `torch==2.15.0+cpu` from the PyTorch index | One wheel of 171 MB, no GPU libraries |

So the job adds three lines to the environment and one index:
sentence-transformers, transformers and torch, at the versions installed on
the laptop (read from the lock file's environment, not typed), torch as the
CPU-only build. These are the libraries that decide the vectors. numpy, pandas
and the Spark client stay as the platform has them.

**Code.** The package is not installed as a wheel, because that would install
its dependencies as well. Its source and `params.yaml` are copied to the
user's folder in the workspace, under the same paths as in the repository,
and the task puts that folder on the import path. The `Embedder` and the text
template that run on Databricks are the files the service uses.

**What the task does** (`src/embedding_service/embedding_table.py`):

| Step | Why |
| --- | --- |
| Reads the latest version number and the content hash of the product table | The vectors will say which data they belong to |
| Reads the products `VERSION AS OF` that number | A change to the table during the run cannot mix in |
| Builds the texts, loads the model commit of `params.yaml`, encodes | The same code path as the batch job on the laptop and the service |
| Lands the vectors in the volume as parquet, then `CREATE OR REPLACE TABLE ... AS SELECT` from the file | The same two steps as for the products; one commit holds vectors and lineage |
| Writes the lineage as table properties | Source table, its version and content hash, model name and commit, text template, dimension, library versions: the `manifest.json` of the laptop, inside the table |
| Hashes data, model and text template into one key; same key on the table: stops | The same input gives the same vectors, so nothing is embedded twice. A build cache for a batch job |

**First run, 2026-12-10** (environment 6, 4 ARM CPUs):

| Measured | Value |
| --- | --- |
| Run | Success: queue 0 s, setup 2 s, execution 399 s |
| Before the task's first line | About 74 s of the 399: installing the three libraries, starting Python, imports (not timed separately) |
| Read 20,000 products at version 2 | 0.9 s |
| Load the model from Hugging Face | 9.7 s |
| Embed | 298.5 s: 67 products per second |
| Land the parquet file and create the table | 15.6 s; the file is 31.5 MB (20,000 x 384 numbers of 4 bytes are 30.7 MB: vectors do not compress) |
| Table | Version 0, `product_id string, embedding array<float>`, 20,000 rows, 20,000 distinct ids, every vector 384 long with length 1.0, no product without a vector |
| Libraries used | torch 2.15.0+cpu, sentence-transformers 6.3.0, transformers 5.26.0 (ours), numpy 2.3.4 (the platform's) |
| The same job again | Success in 44 s of execution: "already holds the vectors of this input", nothing embedded, the history still has one version |

Found:

- **The environment took the extra index.** The `--extra-index-url` line was
  accepted and torch came as the CPU-only build: the properties of the table
  say `2.15.0+cpu`.
- **The table carries its lineage.** Source table and version, the content
  hash of the data, model commit, text template and library versions are
  properties of the table, written in the commit that wrote the vectors.
- **Parity holds, bit equality does not.** `make dbx-parity` compared all
  20,000 products: smallest cosine 1.000000, largest difference in one number
  3.5e-07, and not one vector identical bit for bit. Same model commit, same
  torch version, same text and data; the build of torch, numpy and the
  machine differ. The differences are the last bits of a 32-bit float, far
  below anything a similarity search can see. Two consequences: a hash of the
  vectors is not the same on two platforms, so the job's key is built from
  the inputs, never from the output; and "same vectors" has to be a measured
  tolerance, not an equality.
- **A run that does nothing still costs 44 seconds.** The key is compared
  inside the task, so the compute starts and the libraries are there before
  the answer is "nothing to do". That is the fixed price of a run on this
  platform; the 355 seconds saved are the model work.
- **Eleven times slower than the laptop.** 67 products per second here, about
  750 on the laptop, with the same model and batch size. The cause is not
  measured yet. This service met one such cause before (thread pools larger
  than the CPU share, see "Thread pools and the CPU limit"), but that is a
  suspicion until the thread counts on this machine are read. For 20,000
  products five minutes are fine; for a catalog of millions this number
  decides the design (more tasks in parallel, or GPUs).

### Training and the model registry

The third step of the pipeline, as a task on serverless compute. It reads the
embeddings table and the product table, trains the same classifier as
`make train` and registers it in Unity Catalog as
`workspace.embedding_service.product_category_classifier`.

```bash
make dbx-train     # trains once on serverless compute, registers a version with the alias "candidate"
make dbx-model     # shows the versions and where the aliases point (changes nothing)
make dbx-promote   # points "champion" at the candidate (or: make dbx-promote VERSION=N)
```

**What changes when MLflow is managed.** The calls in the code are the same
ones. What they talk to is different:

| | On the laptop (`make mlflow-ui`) | In the workspace |
| --- | --- | --- |
| Tracking server | A process to start, a sqlite file and a folder | Part of the workspace; code that runs there needs no address |
| Experiment | A name | An object in a workspace folder, with permissions of its own |
| Model registry | The same server | Unity Catalog: the model is `catalog.schema.model`, an object of the schema like a table |
| Who may register or load | Whoever reaches the port | Whoever was granted it: `CREATE MODEL` on the schema to register, `EXECUTE` on the model to load |
| What a version must have | Nothing | A signature (the columns and types it takes and returns) |
| Pointing at a version | Aliases | Aliases; the older "stages" do not exist |
| Where it came from | The tags this project writes | The same tags, and the tables as inputs of the run, which the catalog can draw as lineage |

**The task** (`src/embedding_service/classifier_model.py`):

| Step | Why |
| --- | --- |
| Reads the properties of the embeddings table and refuses vectors of another model commit | The classifier is only valid for the embedding model it was trained on |
| Reads the vectors at their latest version and the products at the version the vectors were made from | Labels and vectors belong to the same state of the catalog, whatever was loaded since |
| Hashes the key of the vectors and the classifier parameters into a training key; a version with that tag exists: stops | A scheduled run with nothing new registers nothing |
| Trains with `train_and_evaluate`, the function `make train` uses | One implementation, two places to run it |
| Logs parameters, metrics, the report and the model to the experiment; registers the version; copies the lineage onto it as tags; sets `candidate` | The registry alone answers what produced a version |

**Dependencies.** One line is added to the environment: scikit-learn at the
version of the lock file (the platform has 1.7.2, the lock file 1.9.1). The
model is a pickle of scikit-learn objects and the service loads it with the
version of the lock file. Resolved for the platform before any run: it comes
with numpy 2.3.4 kept. MLflow is not added: the client the platform ships is
its way to its own tracking server.

**Checked before the first run** (read-only):

| Check | Result |
| --- | --- |
| Experiments in the workspace | None |
| Default registry of the MLflow client against the workspace | `databricks-uc` |
| Registered models visible | About a hundred in `system.ai` (models Databricks shares), none of ours |
| The versioned join the task sends | 20,000 rows, every product has a label, 112 product types |
| The same training on the laptop, vectors made on the laptop | accuracy 0.869464, macro F1 0.877111; 54 classes, 15,440 train rows, 3,861 test rows, 699 rows of rare classes left out |

**First run, 2026-12-10** (environment 6, 4 ARM CPUs):

| Measured | Value |
| --- | --- |
| Run | Success: queue 0 s, setup 2 s, execution 91 s (about 54 s of it before the task's first timer: installing scikit-learn, starting Python, imports) |
| Read 20,000 vectors and labels through Spark into pandas | 5.5 s |
| Train | 20.9 s (1.0 s on the laptop) |
| Log the model, register the version, tags, alias | 10.9 s |
| Registered | Version 1 of `workspace.embedding_service.product_category_classifier`, status READY, alias `candidate`, 14 lineage tags |
| Metrics | accuracy 0.869982, macro F1 0.876863; 54 classes, 15,440 train rows, 3,861 test rows, 699 left out |
| Libraries | scikit-learn 1.9.1 (ours), mlflow 3.12.0 and numpy 2.3.4 (the platform's) |
| Machine | 4 CPUs; thread pools: OpenBLAS 4, OpenBLAS 4, OpenMP 4 |
| Lineage in Unity Catalog | Both tables point downstream to version 1 of the model; each table points upstream to its file in the volume |
| The same run again | Success in 33 s of execution: "nothing trained, no new version"; the model still has one version and the experiment one run |
| `make dbx-promote` | `champion` now points to version 1 (was not set); `candidate` still points to it too |

Found:

- **The platform's MLflow was enough.** `mlflow-skinny` 3.12.0, as the
  environment ships it, logged the scikit-learn model and registered it in
  Unity Catalog. Nothing of MLflow had to be installed.
- **The same training does not give the same model.** The expectation before
  the run was the laptop's numbers. Three trainings with the same seed, split
  and scikit-learn version gave three results:

  | Vectors from | Trained on | Correct of 3,861 | accuracy |
  | --- | --- | --- | --- |
  | Laptop | Laptop | 3,357 | 0.869464 |
  | Databricks | Laptop | 3,360 | 0.870241 |
  | Databricks | Databricks | 3,359 | 0.869982 |

  The vectors differ by at most 3.5e-07, and that is enough: the two models
  trained on the laptop disagree on 9 of 3,861 test products, their
  coefficients differ by up to 0.05, and the optimizer stopped after 131 and
  136 iterations. The optimizer stops at a tolerance, not at an exact point,
  and small differences in the input or in the machine's arithmetic move
  where it stops. All three are within 0.08 percentage points. So parity for
  a trained model is a tolerance on its metrics, as parity for vectors is a
  tolerance on cosine; and what makes a model reproducible is the registered
  version, not running the training again.
- **Lineage is recorded where Spark does the work.** Unity Catalog shows
  table to model for both tables, because the run declared them as inputs.
  It does not show products to embeddings: the vectors leave Spark, are made
  in pandas and come back as a file, so the catalog sees only the file. That
  link exists because the job writes it as table properties.
- **The version says it was trained from uncommitted code.** The tag
  `git_dirty` is `true` and `git_commit` names the last commit before this
  work: the run was started before the code was committed. The tag did what
  it is for.
- **Slow again, and not for the reason suspected.** Training took 20.9 s
  against 1.0 s on the laptop, after 67 against 750 products per second in
  the embedding job. Each thread pool has 4 threads on 4 CPUs, so the pools
  are not larger than the machine, unlike in the container of Stage 3. The
  cause is still not measured.

### Why serverless is slower: one benchmark, two machines

The embedding job makes about 70 vectors a second on serverless compute and
about 750 on the laptop. Two guesses were wrong before anything was
measured: the thread pools are not oversubscribed (4 threads on 4 CPUs), and
the laptop does not use its GPU (`Embedder.load()` pins `device="cpu"`).

```bash
make benchmark       # this machine: 500 products with 1, 2, 4 ... threads
make dbx-benchmark   # the same function on serverless compute, then both side by side
```

The same function runs on both machines (`embedding_service/benchmark.py`),
on the same texts (a hash of the texts is compared), with the libraries of
the embedding job. It varies one thing, the number of threads, and records
what the speed can depend on: the processor, the cores the process may use,
the limit of the container, and the math library torch was built with.

Both machines, 2026-12-10, texts per second:

| Threads | Laptop (Apple M3 Pro, torch built with Accelerate) | Serverless (Neoverse V1, torch built with OpenBLAS and oneDNN) | Laptop is |
| --- | --- | --- | --- |
| 1 | 425 | 67.7 | 6.3 times faster |
| 2 | 583 | 69.6 | 8.4 times faster |
| 4 | 713 | 65.6 | 10.9 times faster |
| 6 (laptop's own choice) | 736 | | |

The serverless machine: 4 CPUs, all usable, no limit from the container
(`cpu.max` is `max 100000`), torch 2.15.0+cpu using 4 threads by itself.

- **On serverless, threads add nothing.** One thread makes 67.7 texts a
  second, four make 65.6. The four CPUs the machine reports do not show up
  in the work.
- **So the gap has two parts.** One thread is 6.3 times slower than on the
  laptop, and the laptop gets another 1.7 times from its threads while
  serverless gets none: together the 10.6 times measured overall.
- **A bigger machine would not help.** More CPUs are more threads, and
  threads change nothing here. That decision is settled by the measurement.
- **The builds differ as expected, but that is not shown to be the cause.**
  Accelerate on macOS, OpenBLAS and oneDNN on Linux for ARM. A different
  library can explain a slower thread; it does not by itself explain why
  four threads are no faster than one.
- **Even on the laptop the work is not very parallel.** With six threads
  about two cores are busy (processor time per second: 2.1).
- **Measured again alone, the numbers are the same** (68.2, 69.3, 66.8):
  the pipeline run that the trigger started during the first measurement
  did not disturb it.

The second run measured two more things, to find out why threads add
nothing: the processor time the process used per second, and the same plain
Python work in 1, 2 and 4 separate processes.

| | Laptop | Serverless |
| --- | --- | --- |
| Cores busy with 1 thread asked | 1.0 | 1.8 |
| Cores busy with 4 threads asked | 1.9 | 1.9 |
| Plain Python work, 1 process | 0.39 s | 0.85 s |
| The same in 2 processes at once | 0.38 s: 2.1 times the work | 0.92 s: 1.8 times the work |
| The same in 4 processes at once | 0.40 s: 3.9 times the work | 1.84 s: 1.9 times the work |

- **The machine reports four CPUs and does the work of two.** Four processes
  take twice as long as one or two. Nothing the process can read says so:
  4 CPUs, all usable, no limit in `cpu.max`. Only doing work shows it.
- **The embedding already uses both, whatever number of threads is asked
  for.** 1.8 to 1.9 cores are busy in every row, also with one thread: on
  this build something besides the threads torch counts keeps a second core
  busy. Whether that core does useful work or waits actively was not
  measured.
- **So there is nothing left to split.** Dividing the products over four
  processes was the cheap fix I had in mind; with two cores' worth of
  machine and 1.9 of them busy it would gain nothing. Not built.
- **One core is 2.2 times slower for plain Python** (0.85 s against 0.39 s),
  and the embedding is 6 times slower at its best against one laptop thread.
  The slower core accounts for 2.2 of those 6 times; the remaining factor
  of about 2.7 is in how this build of torch runs the model, and which part
  of that (the math library, the threads) is not determined.

Where this leaves the decision:

| Option | What the measurements say |
| --- | --- |
| A bigger machine of the same kind | Not offered on Free Edition; and the reported CPU count is not what the work gets |
| More processes on this machine | Nothing to gain: two cores' worth, both busy |
| Another runtime for the model (another build, ONNX) | Could address the unexplained part; not tried |
| A GPU, or compute of your own in a paid workspace | The option for a catalog of millions; not available here |

For this project the speed stays as it is: 20,000 products take seven
minutes, the job skips when nothing changed, and the development target
tries a change on 2,000. What carries over is the method: before asking for
more CPUs, measure whether the work can use them, and whether the CPUs are
there.

### The pipeline as a bundle

`make dbx-embed` and `make dbx-train` each send one run from the laptop: a
person decides the order and waits. `databricks.yml` declares the pipeline
instead: one job, two tasks, training after the vectors. A bundle is that
file plus the code it points to; the CLI makes the workspace match it.

```bash
make dbx-validate   # checks databricks.yml against the workspace (deploys nothing)
make dbx-plan       # what a deploy would create, change or delete (deploys nothing)
make dbx-deploy     # copies the code to the workspace, creates or updates the job
make dbx-run        # runs the job now, waits, prints what each task did
make dbx-results    # what each task did in the last run, whoever or whatever started it
```

Each command takes the target: `make dbx-plan BUNDLE_TARGET=prod`. Without
it the target is `dev`.

| In this project before | In the bundle |
| --- | --- |
| `terraform plan` / `apply`, state in S3 | `bundle plan` / `deploy`, state in a folder of the workspace |
| A Helm chart with values per environment | `databricks.yml` with targets |
| `copy_to_workspace()` in `lakehouse.py` | `sync.paths`: what is copied |
| `jobs.submit` from the laptop, one run, no job left behind | A job that exists in the workspace: it has a history, can get a schedule and permissions |
| The order of two `make` commands | `depends_on` |
| `job_dependencies()` in Python | `environments` in YAML, kept equal to the lock file by `tests/test_bundle.py` |

**Development mode.** The target `dev` has `mode: development`. Resolved
against the workspace (`bundle validate`, read-only):

| What | Value |
| --- | --- |
| Job name | `[dev <user name>] embedding-service-pipeline`, tagged `dev: <user name>` |
| Files | `/Workspace/Users/<user>/.bundle/embedding-service/dev/files` |
| State | `/Workspace/Users/<user>/.bundle/embedding-service/dev/state` |
| Schedules and triggers | Paused |
| Deployment lock | Off: two people do not share a development copy |
| Engine | The CLI calls the workspace's APIs itself (no Terraform) |

So every engineer deploys a copy of the job of their own, from their own
working tree, and the copies do not collide.

**Checked before the first deploy** (read-only):

| Check | Result |
| --- | --- |
| `bundle validate` | Validation OK |
| `bundle plan` | `create jobs.pipeline`: 1 to add, 0 to change, 0 to delete |
| `bundle sync --dry-run` | Only `jobs/`, `params.yaml` and the `.py` files of `src/`; no tests, no infrastructure, no caches |
| Parameters after substitution | Each task gets the folder of the copied files; training also gets the git commit, whether the tree was clean, and the experiment's path |

**First deploy and run, 2026-12-10:**

| Step | Result |
| --- | --- |
| `make dbx-plan` | `create jobs.pipeline`: 1 to add |
| `make dbx-deploy` | 38 files uploaded, 1 resource created |
| The job in the workspace | `[dev <user name>] embedding-service-pipeline`, tag `dev`, `train` after `embed`, deployed by a bundle and locked for editing in the UI |
| `make dbx-plan` again | 0 to add, 0 to change, 0 to delete, 1 unchanged |
| `make dbx-run` | Success in 76 s: `embed` 48 s, then `train` 24 s, each with 1 to 2 s of setup |
| What the tasks did | Both found their input unchanged: nothing embedded, nothing trained |
| After the run | Embeddings table still at version 0, products at 2, the model has one version |

Found:

- **The tasks import from the folder the bundle copies to.** The same entry
  points as the single-task commands, started from
  `.bundle/embedding-service/dev/files` instead of the folder
  `copy_to_workspace()` filled.
- **The tasks run one after the other, each on compute of its own.** `train`
  started 51 s after the run: when `embed` had finished. Each task installs
  its own environment; nothing of the first is reused by the second.
- **76 seconds is the price of a pipeline run with nothing to do.** A
  schedule of once an hour would spend about half an hour of compute a day
  on finding nothing. A trigger on the product table changing would spend it
  only when there is work.
- **`bundle run` prints the log of each task.** The marked result lines of
  both tasks arrive in the terminal, so a failing task is readable without
  opening the workspace.

**What development mode does not separate.** The job is a copy; the tables
it writes are not, unless the tasks are told where to write. In the first
deploy both targets would have read the schema from `params.yaml`, the same
for everyone: a change to a parameter in a development copy would have
rewritten the table everybody reads. The targets below close that gap.

#### Targets: `dev` and `prod`

What differs between the targets is a variable of the bundle; each target
sets it, and the job passes it to the tasks as arguments.

| | `dev` | `prod` |
| --- | --- | --- |
| Mode | `development` | `production` |
| Job name | `[dev <user name>] embedding-service-pipeline` | `embedding-service-pipeline` |
| Files and state | `.bundle/embedding-service/dev` in the folder of whoever deploys | `.bundle/embedding-service/prod`, a root path the file must name |
| Schema (tables, volume, model) | `embedding_service_dev` | `embedding_service` |
| Products embedded | The first 2,000 by id | All |
| MLflow experiment | In the folder of the copy | The one `make dbx-train` uses |
| The trigger on the product table | Paused | Active |

```bash
make dbx-products SCHEMA=embedding_service_dev   # the product table of the development schema
make dbx-deploy                                  # the development copy of the job
make dbx-run                                     # embeds the sample, trains on it
make dbx-deploy BUNDLE_TARGET=prod               # the production job
make dbx-run BUNDLE_TARGET=prod
```

- **The schema is an argument, not a second parameters file.** `--schema`
  reaches `load_params()`; the table and model names stay those of
  `params.yaml`. The commands on the laptop follow with `SCHEMA=`.
- **The sample is part of the input key.** 2,000 vectors are other output
  than 20,000, so `max_products` goes into the hash that decides whether the
  work is done. The key of the whole table is the one it had before samples
  existed: nothing in production is embedded again because of this change.
- **A sample is for trying the pipeline, not for judging the model.** Of the
  first 2,000 products, 1,185 are in one of the 12 product types with at
  least 50 examples (measured with a query); the whole table has 54 such
  types. The model of the development schema proves that the code runs.
- **Production mode asks for one place.** Without `workspace.root_path` the
  CLI refuses the target: "to make sure only one copy is deployed". With
  `/Workspace/Shared/...` it warns that every user of the workspace can
  write there, which is the code the production job runs. The path is in the
  folder of whoever deploys; in a team that is the service principal of the
  CI pipeline, and nobody deploys production from a laptop.

Checked before deploying (2026-12-10):

| Check | Result |
| --- | --- |
| `make dbx-validate`, `make dbx-plan` (dev) | Validation OK; `update jobs.pipeline`: 0 to add, 1 to change |
| What the plan compares | Three values per field: the last deploy, the file, and the job as the workspace has it now (`GET /api/2.2/jobs/get`). A change made outside the bundle shows up as a difference, and the next deploy puts the file's value back |
| `prod` with the shared root path | Resolves: job without prefix or tag, no presets, schema `embedding_service`, `--max-products 0`; plan: 1 to add; one warning (above) |
| `prod` with the root path of the file | Checked by the first `make dbx-plan BUNDLE_TARGET=prod`: 1 to add, no warning |

First run of the development target, 2026-12-10:

| Step | Result |
| --- | --- |
| `make dbx-products SCHEMA=embedding_service_dev` | Schema, volume and table created: version 0, 20,000 rows, the same content hash as production |
| `make dbx-deploy` | 7 files uploaded (the ones that changed), job updated: 0 created, 1 changed |
| `make dbx-run` | Success in 162 s: `embed` 116 s, then `train` 41 s |
| `embed` | 2,000 rows, 384 dimensions, input key `3b711db308e9`; load model 16.0 s, embed 28.3 s (71 products/s), write 16.1 s |
| `train` | Version 1 of the model in the development schema, alias `candidate`: accuracy 0.869, macro F1 0.840 on 12 classes (948 train rows, 237 test rows, 815 left out); train 1.8 s, register 10.7 s |
| Experiment | Created by the first run in the folder of the copy: `.bundle/embedding-service/dev/product-embeddings` |
| Production after the run | Embeddings table still at version 0 with 20,000 rows; the model still has one version, `champion` on it |

Found:

- **The copy is separate now.** A run that embedded and trained left the
  production schema as it was. The development table records its own
  lineage: `max_products = 2000`, made from version 0 of its own product
  table.
- **The whole pipeline in under three minutes instead of eight.** The same
  two tasks on all products took 399 s and 91 s when they did the work.
- **About half of the run is not our code.** The steps the tasks time add up
  to 63 s of the 116 s of `embed` and to 15 s of the 41 s of `train`; the
  rest is installing the environment and starting Python and Spark, the same
  48 s and 24 s the tasks took when they had nothing to do. A sample makes
  the work smaller, not the start.
- **The sample embeds at the speed of the whole table.** 71 products a
  second here, 67 on 20,000: the slowness against the laptop is in the
  throughput, not in a start-up cost that a longer run would spread out.
- **The numbers of the sample are not the numbers of the model.** 12 classes
  instead of 54; an accuracy close to production's is a coincidence of an
  easier problem with less data, not a result.

First deploy and run of the production target, 2026-12-10:

| Step | Result |
| --- | --- |
| `make dbx-plan BUNDLE_TARGET=prod` | `create jobs.pipeline`: 1 to add; no warning about the root path |
| `make dbx-deploy BUNDLE_TARGET=prod` | 38 files uploaded to the target's own folder, 1 resource created |
| Jobs in the workspace | `embedding-service-pipeline` and `[dev <user name>] embedding-service-pipeline`, both deployed by a bundle and locked in the UI |
| `make dbx-run BUNDLE_TARGET=prod` | Success in 82 s; both tasks found their input unchanged |
| The input key of the whole table | `f8af998e87db`, as before samples existed: nothing embedded again, the table still at version 0 |

Each target has files and state of its own: the development copy got the 7
changed files, production all 38. One commit is deployed to two places, one
after the other, as one image is released to two namespaces.

#### When the job runs: a trigger on the product table

The job has no schedule. It starts when `products` of its schema gets a new
version, after the table has been quiet for 60 seconds.

| | Schedule (cron) | Table update trigger |
| --- | --- | --- |
| Starts | By the clock | When the watched table has a new version |
| A day without new products | 24 runs of about 80 s that find nothing, at one an hour | No run |
| New products at 10:05 | Embedded at 11:00 | Embedded a minute or two after the load |
| A load in several commits | May run in the middle of it | One run, after the table is quiet |
| What it costs to watch | Nothing | Nothing on compute: the control plane reads the table's history |
| Fits | Work that depends on time: a nightly report, retraining every week | Work that depends on data arriving |

- **Two layers decide, and they answer different questions.** The trigger
  answers "did something happen to the table" and is cheap and coarse: any
  new version starts a run. The input key answers "did what the vectors are
  made from change" and is exact. A new version with the same content starts
  a run that embeds nothing.
- **A run cannot start the next one.** The trigger watches `products`; the
  tasks write `product_embeddings` and the model. A test checks that no
  watched table is one the tasks write.
- **Development mode pauses it.** The same lines resolve to
  `pause_status: PAUSED` in `dev` and `UNPAUSED` in `prod` (read from
  `bundle validate`): a copy of the job never starts by itself.
- **The run could be told what changed.** A triggered run can receive the
  version that started it (`{{job.trigger.table_update.version}}`). The
  tasks do not take it: they read the latest version and record which one
  that was, so a run started by hand and a triggered one behave the same.

Checked before deploying (2026-12-10): `bundle plan` shows one field to
update in each target, `trigger`. From the documentation: managed Delta
tables in Unity Catalog are supported; the identity the job runs as needs
`SELECT` on the table; a trigger can watch up to 25 tables; what counts is
"data changes such as updates, merges, and deletes".

Tried on the production target, 2026-12-10:

| Step | Result |
| --- | --- |
| `make dbx-deploy` (dev), then `BUNDLE_TARGET=prod` | 0 files uploaded, 1 resource changed in each: only the job definition differs. In the workspace the trigger is `PAUSED` in dev, `UNPAUSED` in prod |
| An `UPDATE` of one row to its own value, seconds after the deploy | Version 3 of the table at 14:27:18 UTC. No run, not in ten minutes and not in four hours |
| The same `UPDATE` again | Version 4 at 18:36:32 UTC. A run started by itself at 18:37:42, 70 s later: the 60 s of quiet plus 10 s |
| The triggered run | Trigger `TABLE`; `embed` 46 s, `train` 24 s; both found their input unchanged |

- **Free Edition runs the trigger**, and the start is fast: ten seconds
  after the wait is over.
- **A change that lands right after the trigger is created can be missed.**
  The first `UPDATE` came seconds after the deploy and never started a run;
  the second did within 70 seconds. The explanation that fits is that the
  trigger took the table as it found it at its first look, version 3
  included, as the starting point. Not proven: nothing in the job's state
  says which version the trigger last saw. What follows for operations:
  after deploying a trigger, do not assume the next load is covered; check
  that a run started, or start one by hand.
- **The two layers did what they are for.** A new version with the same
  content started a run (the trigger is coarse), and the run embedded and
  trained nothing (the input key is exact): 75 seconds of compute to find
  out that a rewrite of one row to its own value changed nothing.

**"Read-only" has a footnote.** Checking the production target the first
time left an empty folder in the workspace
(`/Workspace/Shared/.bundle/embedding-service/prod/files`): `bundle validate`
or `bundle plan` creates the folder the files will go to when it is not
there. On the development target, where the folder existed, the debug log of
both commands shows only `GET` calls. The first `bundle plan` of the
production target with its final root path left three folders there
(`files`, `state`, `artifacts`). Nothing is deployed by either command, but
"changes nothing" was too strong, and the help text of the Makefile says so
now. The folder under `/Workspace/Shared` is empty and unused since the root
path moved.

#### A library upgrade: the vectors are checked, not embedded again

The input key decides whether the job embeds. What belongs in it is one
question: can this setting change what a vector means?

| Setting | In the key | Why |
| --- | --- | --- |
| Content of the products, model and its commit, normalization, text template, size of the sample | Yes | Each of them makes other vectors: other products, another model, other text |
| Batch size, number of threads, the machine | No | They change the speed. Measured on the laptop, 500 products: batches of 8 instead of 64 leave 327 vectors identical bit for bit, the rest differ by at most 1.6e-07, lowest cosine 1.000000 |
| Versions of torch, transformers, sentence-transformers, numpy | No, but written on the table | They should not change the vectors, and a patch release must not cost seven minutes of embedding. But "should not" is an assumption |

The third row is the one this section is about. Until now the assumption was
checked by hand: `make dbx-parity` after the first run on Databricks. A job
that starts by itself cannot rely on somebody remembering that, so the job
checks itself:

| The table already holds the vectors of this input, and | The job |
| --- | --- |
| the environment has the libraries the vectors were made with | skips, as before: no model is loaded |
| the libraries differ and were not checked before | embeds the first 200 products again and compares them with the stored vectors |
| ... the vectors match (every cosine at least 0.9999) | writes the checked libraries on the table (`embedding_service.verified_with`), then skips. The next run does not ask again |
| ... the vectors differ | fails, and changes nothing: no vectors are replaced, nothing is marked. Every run fails until somebody decides |

- **Why fail instead of embedding again?** Other vectors after an upgrade
  are not a new input, they are a finding. The classifier was trained on the
  old ones and the service that embeds a query must make the same vectors as
  the batch job. Replacing the table silently would hide that; the failed
  task makes the job red, and a red job is what monitoring already watches.
- **Why 200 products and not all?** The check has to cost little next to
  what it saves: 200 products are three seconds of embedding on serverless
  plus loading the model, against seven minutes for the table. A library
  that changed the vectors changes them for every text, not for one in a
  thousand: that is the assumption behind a sample.
- **The answer is kept on the table, as a property.** That makes a new
  version of the table with the same rows. Training does not run again
  because of it: its key is made from the input key of the vectors, not from
  the version of the table.
- **The threshold is a cosine, not equality.** Tried on the laptop with the
  real model, same code and same libraries, 200 products against the vectors
  of the batch job: 163 identical bit for bit, the largest difference
  1.3e-07, lowest cosine 1.000000. The products were embedded in other
  batches, that is all. A check for equality would fail on every run.
- **What a failing check looks like**, same setup with the first ". " of
  every text replaced by " | ": no vector identical, largest difference
  0.085, lowest cosine 0.890745. Four orders of magnitude away from float
  noise: the threshold of 0.9999 sits between two very different things.

```bash
make dbx-embed VERIFY=1   # one run: compares 200 products also when the libraries are the same
```

Run on serverless against the production table, 2026-12-10:

| | |
| --- | --- |
| Run | Success, execution 64 s (the run that only skips takes about 48 s: the check cost about 16 s) |
| Compared | The first 200 products |
| Lowest cosine | 1.000000 |
| Largest difference in one number | 1.34e-07 |
| Identical bit for bit | 178 of 200 |
| Libraries | The same as the ones on the table: numpy 2.3.4, sentence-transformers 6.3.0, torch 2.15.0+cpu, transformers 5.26.0 |
| Table | Still version 0: a check that was asked for writes nothing |

- **Same machine type, same libraries, and still 22 of 200 vectors differ in
  their last bits.** The 200 products were embedded in other batches than
  when they were part of 20,000. This is the floor of the measurement: what
  "the same vectors" looks like when nothing changed.
- **The check costs about a quarter of a minute**, against seven minutes for
  embedding the table again.
- **Deployed to both targets the same day**: 6 files uploaded and the job
  changed in each (its `--git-commit` argument carries the new commit); no
  run started. The first deploy to production went out from a tree with
  three uncommitted files, and the job said so: `--git-dirty true`. That
  flag is the reason to pass it: the next model would have been tagged as
  made from code that no commit describes. Committed, then deployed again.
- **What a failed check asks for, and what is missing.** Two ways out: take
  the upgrade back, or accept the new vectors on purpose. The second is more
  than embedding again. Measured on the laptop with vectors changed on
  purpose (another separator in every text, mean cosine 0.968 to the old
  ones): the classifier trained on the old vectors keeps its accuracy almost
  (0.8695 with old vectors, 0.8614 with new ones), but gives another answer
  for 3.7% of the same products; trained again on the new vectors it is back
  at 0.8710. So new vectors mean: train again, release the new model, and
  move every other place that embeds (the service that embeds a query) to
  the same libraries at the same time. The job has no switch for that yet.
  Dropping the table would embed again, but training would skip, because
  its key is made from the unchanged input key. The right switch is a
  number in the input key ("generation of the vectors") that a person
  raises; not built until a real upgrade needs it.
- **Not seen in the workspace:** the check that starts by itself. It is
  covered by tests with a fake of Spark and runs for the first time with the
  first real upgrade. The laptop has numpy 2.5.5 where the table says 2.3.4:
  the kind of difference the check exists for.

### Model Serving: the classifier behind a managed endpoint

Stages 2 to 4 built a service by hand: a container image, a Helm chart, an
autoscaler, a role to read the model from S3, metrics. Model Serving is the
managed answer to the same question, "how does a request reach a model?":
name a version of a registered model, get an HTTPS endpoint.

| What our own service needed | Who does it with Model Serving |
| --- | --- |
| `Dockerfile`, image build, ECR | Built by Databricks from the libraries the model version recorded (`requirements.txt` inside the model) |
| Loading the model at start (from S3, by version) | The version named in the endpoint's config, read from Unity Catalog |
| Deployment, Service, Ingress | The endpoint: `https://<workspace>/serving-endpoints/<name>/invocations` |
| HPA on requests per second | Workload size (Small: 4 requests at the same time) and scale to zero |
| IRSA role, network policy | Permissions on the endpoint and on the model in Unity Catalog |
| Prometheus metrics, Grafana | The endpoint's own metrics page; requests can be logged to a table |
| Rollout and rollback | A change of the served version; two versions can share the traffic |

**What exactly is served.** The champion version in Unity Catalog, read
back from the registry:

| | |
| --- | --- |
| Flavor | scikit-learn 1.9.1, a pickled model of 183 KB |
| Input | A tensor of 32-bit floats, shape (any, 384): embeddings |
| Output | One string per row: the category |
| Libraries it asks for | mlflow 3.12.0, scikit-learn 1.9.1, pandas, cloudpickle and three more |
| Example request | `serving_input_example.json`, written when the model was logged: `{"inputs": [[0.045, 0.106, ...]]}` |

- **The endpoint takes a vector, not a text.** The registered model is the
  classifier alone. Our own service takes a product name and description,
  embeds them and classifies; a caller of this endpoint has to embed first,
  with the same model commit and text template. That is the price of
  registering only the last step, and it is the main point of the
  comparison still to come.
- **A signature is not optional here**: Unity Catalog refuses a model
  without one, and the endpoint checks requests against it.

**The endpoint is part of the bundle, in production only**
(`targets.prod.resources.model_serving_endpoints` in `databricks.yml`):
Small, scale to zero, one served version.

- **A version number, not the alias.** Every example in the documentation
  names a number, and aliases are not mentioned for endpoints. So three
  places now name a version of the classifier: `databricks.yml` (what a
  deploy asks for), the endpoint (what it serves, and what it is switching
  to), and the alias `champion` (what the project calls released). `make
  dbx-serving` reads all three and says where they disagree.
- **Promotion becomes a change of a file.** Raising the number and deploying
  is the release, reviewable as a pull request: the same idea as an image
  tag in a Helm values file. The alias stays for readers that follow it
  (the training job's reports, our own service).

```bash
make dbx-serving                     # asked for, served, released: three versions side by side (changes nothing)
make dbx-deploy BUNDLE_TARGET=prod   # creates the endpoint, or changes what it serves
```

From the documentation: creating an endpoint takes about ten minutes; with
scale to zero it stops after 30 minutes without a request and the next
request usually waits 10 to 20 seconds, sometimes minutes, with no promise;
a request may be 16 MiB and run 597 seconds. Free Edition has "limits on the
number of active endpoints" and no GPU endpoints. Not stated there: how many
endpoints Free Edition allows, and whether `bundle deploy` waits until the
endpoint is ready.

Deployed, 2026-12-10:

| | |
| --- | --- |
| `make dbx-deploy BUNDLE_TARGET=prod` | 1 file uploaded, 1 resource created (the endpoint), 1 changed (the job: its commit, and `--git-dirty false` again) |
| Free Edition | Allowed the endpoint |
| Created | 19:13:42 UTC |
| Ready | By 19:17:01 UTC at the latest, when it was first looked at: under three and a half minutes, where the documentation says about ten. A model of 183 KB with seven libraries is a small build |
| State | `READY`, `NOT_UPDATING`; the served entity `DEPLOYMENT_READY`, Small, scale to zero on |
| `make dbx-serving` | The file, the endpoint and the alias name version 1: in step |

Not determined: whether `bundle deploy` waited for the endpoint or returned
before it was ready; the endpoint was ready by the time anyone looked.

Checked before deploying: `bundle validate` of the production
target passes; `bundle plan` says `create model_serving_endpoints.classifier`,
1 to add, and the development target is unchanged; `make dbx-serving` says
the file asks for version 1, `champion` is version 1, and the endpoint does
not exist.

#### Asking the endpoint: the same answers, and what a request costs

The endpoint takes vectors, so whoever calls it has to make them. Two
questions follow, and each gets a measurement.

**Does it matter where the vector was made?** The classifier was trained on
vectors made on Databricks; a caller makes its vectors somewhere else, with
its own libraries. Measured for all 20,000 products with the champion model:
the vectors of the laptop (numpy 2.5.5, torch built with Accelerate) against
the vectors in the table (numpy 2.3.4, torch built with OpenBLAS).

| | |
| --- | --- |
| Vectors identical bit for bit | 0 of 20,000 |
| Lowest cosine | 1.000000 |
| Answers of the classifier that differ | 0 of 20,000 |
| Largest change of one probability | 3.3e-06 |
| Smallest gap between the first and the second category of any product | 1.2e-04 |

- **No answer changes, and it is not luck**: the closest call among 20,000
  products has a gap of 1.2e-04 between its two best categories, 37 times
  the largest change the other machine makes.
- **What the caller must share is the input, not the machine**: the same
  model commit, the same text template, normalization. Those are the fields
  of the input key. Libraries may differ as long as somebody measures that
  they give the same vectors, which is what the check of the job does for
  the batch side. A caller needs the same check on its side: for our own
  service that is `make parity`.
- **The endpoint cannot check any of this.** It sees 384 numbers. A caller
  with another text template gets an answer without an error, and one
  product in 27 lands in another category (measured above). This is the
  real cost of serving only the last step.

**Is the endpoint the same model, and how long does a request take?**
`make dbx-predict` plays the caller: 200 products (the same on every run)
with the vectors the laptop made, sent to the endpoint, and every answer
compared with the answer of the same model version loaded on the laptop.

| Timed | Why |
| --- | --- |
| The first request, one product | After 30 minutes without a request the endpoint has no container: this request waits for one |
| 20 requests of one product, one after another | What a caller sees per product: median and slowest |
| One request with all 200 products | What batching buys: one trip instead of 200 |
| The same model on the laptop, one product at a time | The model alone, no network: 0.06 ms. Everything above that is the way to the model |

```bash
make dbx-predict   # asks the endpoint; wakes it, and it then runs until 30 minutes pass without a request
make dbx-serving   # asked for, served, released; and the state of the container
```

First run, 2026-12-10 19:25 UTC, eleven minutes after the endpoint was
created and before it had ever been idle for 30 minutes:

| | |
| --- | --- |
| State before the first request | `READY`, container `DEPLOYMENT_READY` |
| Answers equal to the same version on the laptop | 200 of 200 |
| First request, 1 product | 170 ms |
| 20 requests of 1 product | Median 95 ms, slowest 159 ms |
| 1 request of 200 products | 1.244 s: 6.2 ms per product |
| The same model on the laptop | 0.06 ms per product |

- **The endpoint is the model that was registered**: 200 answers, 200 the
  same. The container Databricks built from the model's `requirements.txt`
  computes what the laptop computes.
- **Of 95 ms, 0.06 ms is the model.** The rest is the way to it: the trip
  from the laptop to the workspace, TLS, the sign-in, routing, JSON. No
  bigger machine makes that shorter.
- **Batching is worth a factor of 15 per product** (6.2 ms against 95 ms),
  but a batch is not free: 200 products take 1.2 s, not 95 ms. The body of
  that request is 1.61 MB of JSON (8.2 KB for one product: 384 numbers with
  17 digits each). Where the 1.2 s go (upload from the laptop, parsing, the
  check against the signature) was not measured; fewer digits would halve
  the body (0.76 MB with six decimals).
- **The numbers repeat.** A second run 74 seconds later: first request
  109 ms, median 95 ms, slowest 187 ms, the batch 1.200 s, 200 of 200
  answers the same. The median did not move by a millisecond; the first
  request and the slowest one are single values and move by tens of
  milliseconds.
- **Not a cold start yet**: the first request took 170 ms and 109 ms because
  the container was running. Each run also starts the 30 minutes again.

**The endpoint measures itself.** `databricks serving-endpoints
export-metrics` returns the text format of Prometheus: requests, 4xx and 5xx
per minute, CPU and memory, the number of requests it is provisioned for (4
while the container runs), and a histogram of the request latency with 72
buckets from 0.5 ms up. `make dbx-predict` reads it twice: before the first
request for the provisioned capacity, which is how a scaled-down endpoint
can be told from a running one, and after the last request for the time the
requests took inside the endpoint. The second splits the 95 ms into "the
endpoint" and "the way to it"; it is the number that can stand next to the
p95 of our own service. Read by hand at 19:28 UTC the histogram was empty,
two minutes after 44 requests: the numbers cover a short window, so they
have to be read right after the requests. Not yet read at the right moment.

The times are measured from the laptop over the internet, so they include
the trip to the region of the workspace. The numbers of our own service in
stages 3 and 4 were measured next to the service; the two are not the same
measurement and are not put in one column.

#### Our own service and Model Serving, side by side

Both answer "which category is this product?" from the same classifier.
Every cell is something this project did or measured, or says that it was
not tried.

| | Our own service on Kubernetes (stages 2 to 4) | Model Serving (stage 5) |
| --- | --- | --- |
| What it took to get an endpoint | A Dockerfile, an image in ECR, a Helm chart, a role for the pod, a cluster: two stages of work | Fifteen lines in `databricks.yml` and one deploy; ready within three and a half minutes |
| What goes in | A product name and description; the service embeds and classifies | 384 numbers; the caller embeds. The classifier alone is registered |
| Who guards the text-to-vector step | The service: one code path for batch and online, checked by `make parity` | Nobody on the serving side; a contract outside the API |
| The same answer as the registered model | "Trousers" 0.9594288 in the pod, 0.9594291 on the laptop | 200 of 200 answers the same as the version loaded on the laptop |
| A request seen from the laptop, median | 186 ms through the tunnel to the cluster; the service needs under 20 ms of that | 95 ms over HTTPS; the model needs 0.06 ms of that |
| A request seen inside | p95 33 ms at 20 requests per second, embedding included (about 30 ms of CPU) | The endpoint's own histogram; not yet read at the right moment |
| Start of a new instance | 10 s with the image on the node, 28 s with a pull of 610 MB | Created in under three and a half minutes; start from zero not yet measured |
| Scaling | An autoscaler we configured: 65 % CPU, at least two pods; measured to follow a ramp to 100 requests per second with 0.42 % refused | A workload size (Small: 4 requests at a time) and scale to zero; the rule is not ours to write. Not load-tested |
| Too much traffic | Load shedding we built: a full queue answers 503 within a millisecond | Not tested |
| Which version runs | `MODEL_VERSION` in the Helm values; `/info` says what a pod loaded | `entity_version` in `databricks.yml`; `make dbx-serving` compares file, endpoint and alias |
| A new version without lost requests | Rolling update: 20 s, none of 7,201 requests failed at 30 per second; rollback measured the same way | A change of the number and a deploy; two versions can share traffic. Not tried |
| Metrics and alerts | Prometheus and Grafana we run, with objectives and alerts we wrote | The same kind of numbers, exported in Prometheus format by the endpoint; no alerts set up |
| Who may call | No address outside the cluster; a role that reads one prefix of one bucket | An HTTPS address of the workspace; every request needs a token with permission on the endpoint |
| Cost of being there | 0.445 USD per hour for the cluster, with or without traffic | Free Edition: no bill. On a paid workspace: for the provisioned capacity, and nothing while scaled to zero. Not measured |
| When it breaks | Ours: the image, the chart, the nodes, the autoscaler | The model and its libraries are ours; the rest is somebody else's |

- **The managed endpoint is cheap exactly where our service was expensive**:
  getting something that answers. Two stages of work against one deploy.
- **And it is silent exactly where our service has an opinion**: how it
  scales, what it does under overload, how a release is checked. Those were
  the parts of stages 3 and 4 that took measuring, and they are the parts
  that are not ours here.
- **The comparison is not like for like in one respect that matters**: our
  service does the embedding, the endpoint does not. A fair second round
  would register the embedder and the classifier as one model and serve
  that; its container would be far larger than 183 KB and every time above
  would move.
- **When each fits.** A model that data scientists own and change often,
  called by a few internal systems: Model Serving, because the platform
  team is not in the path of every release. A service in the request path
  of the shop, with latency objectives and a team that carries the pager:
  a service of our own, because the scaling and overload behaviour have to
  be ours to decide. Many companies run both.

## Project layout

```
params.yaml                    All pipeline parameters
databricks.yml                 The pipeline on Databricks as a bundle: one job, two tasks, their environments, the targets dev and prod
Dockerfile                     Container image of the inference service
.dockerignore                  What may be sent to the Docker build
k8s/
  kind-cluster.yaml            The local Kubernetes cluster (kind), as a file
  namespace.yaml               Namespace of the service, with its pod security rule (both clusters)
  mlflow-external.yaml         A cluster name for the MLflow server on the laptop (local cluster)
  monitoring-values.yaml       Which parts of kube-prometheus-stack run in the local cluster (Prometheus, Grafana)
  metrics-server-values.yaml   Settings of metrics-server in the local cluster (CPU and memory of pods, for the autoscaler)
  loadtest-namespace.yaml      Namespace of the load generator
  loadtest-job.yaml            One run of the load test: k6 as a Job
loadtest/
  slo.js                       The service level objectives, as pass marks of a test run
  common.js                    What the scripts share: the request, the sample texts
  constant-rate.js             k6 script: a fixed number of requests per second
  ramp.js                      k6 script: traffic that grows, stays high and falls again
infra/terraform/               The AWS resources, described with Terraform
  bootstrap/main.tf            The bucket that holds the Terraform state (applied once per account)
  versions.tf                  Terraform and provider versions; where the state is kept
  providers.tf                 Region, and the tags every resource gets
  variables.tf                 Settings
  ecr.tf                       The image repository
  s3.tf                        The bucket of the released models
  vpc.tf                       The network of the cluster: VPC, two public subnets, internet gateway
  eks.tf                       The EKS cluster, its nodes and the IAM roles of both
  irsa.tf                      The role the pods of the service read the model bucket with, and who may take it
  outputs.tf                   What Terraform created, for the Makefile to read
infra/aws-leftovers.sh         Lists what the project still has in AWS (used by "make aws-leftovers")
charts/embedding-service/      Helm chart of the inference service
  Chart.yaml                   Name and version of the chart
  values.yaml                  The settings and their defaults
  dashboards/
    embedding-service.json     The Grafana dashboard of the service
  templates/
    _helpers.tpl               Labels shared by the templates
    serviceaccount.yaml        ServiceAccount: the identity of the pods; on AWS it names their IAM role
    deployment.yaml            Deployment: pods, probes, resources, security context
    service.yaml               Service: one address for the pods
    hpa.yaml                   HorizontalPodAutoscaler: the number of pods follows their CPU use (optional)
    servicemonitor.yaml        Tells Prometheus to scrape the pods (optional)
    dashboard.yaml             ConfigMap that carries the dashboard to Grafana
    prometheusrule.yaml        The alert rules of the service (optional)
jobs/
  probe.py                     Runs on Databricks serverless compute: reports the machine, libraries and reachable hosts
  embed_products.py            Runs on Databricks serverless compute: entry point of the embedding job
  train_classifier.py          Runs on Databricks serverless compute: entry point of the training step
  benchmark_embedding.py       Runs on Databricks serverless compute: entry point of the embedding benchmark
src/embedding_service/
  config.py                    Typed access to params.yaml, local paths
  tables.py                    Table property names and checks for SQL text, shared by the laptop and Databricks
  text.py                      Text preprocessing shared by batch job and service
  embedder.py                  Loads and calls the embedding model (batch job and service)
  embedding_table.py           The embedding job on Databricks: products table in, embeddings table out
  benchmark.py                 How fast a machine embeds with 1, 2, 4 ... threads: the same function on the laptop and on Databricks
  classifier_model.py          The training step on Databricks: embeddings table in, model version in Unity Catalog out
  lakehouse.py                 The Databricks workspace: Unity Catalog names, files in a volume, SQL statements
  lineage.py                   Hashes, git state, library versions
  parity.py                    Compares vectors of a running service with the catalog
  release.py                   A released model version as a folder in S3: its layout, writing it, reading and verifying it
  tracking.py                  MLflow connection settings, alias names
  pipeline/
    prepare_data.py            Step 1
    embed_catalog.py           Step 2
    train_classifier.py        Step 3
    promote.py                 Step 4
    released_version.py        Prints the version "champion" points to (used by "make deploy")
    publish.py                 Copies a model version from the registry to S3 (used by "make publish")
    published.py               Checks that a model version is in S3 (used by "make deploy ON=aws")
    products_table.py          Step 1 on Databricks: the product table as a Delta table (used by "make dbx-products")
    probe_compute.py           Runs jobs/probe.py on serverless compute and prints what it found (used by "make dbx-probe")
    embed_on_databricks.py     Step 2 on Databricks: sends the embedding job to serverless compute (used by "make dbx-embed"; VERIFY=1 asks for a check of the stored vectors)
    ask_endpoint.py            Asks the serving endpoint, compares the answers with the same model version on the laptop, times the requests (used by "make dbx-predict")
    serving_status.py          Which model version the serving endpoint serves, next to databricks.yml and the alias (used by "make dbx-serving")
    compare_embeddings.py      Compares the vectors made on Databricks with the ones made on the laptop (used by "make dbx-parity")
    train_on_databricks.py     Step 3 on Databricks: sends the training step to serverless compute (used by "make dbx-train")
    promote_on_databricks.py   Moves "champion" in Unity Catalog, or shows the versions (used by "make dbx-promote", "make dbx-model")
    pipeline_results.py        Prints what the tasks of the pipeline job did in their last run (used by "make dbx-run")
    benchmark_on_databricks.py Sends the embedding benchmark to serverless compute and compares it with the laptop's
  service/
    __init__.py                Limits library thread pools before they are loaded
    app.py                     FastAPI application: startup, endpoints
    catalog.py                 Catalog vectors in memory (from S3 or from the registry), similarity search
    connections.py             Ends connections that have been open long enough, so that new pods get traffic
    metrics.py                 Prometheus metrics of the service
    registry.py                Loads the classifier (from S3, or from the registry by version or alias), checks it matches the service
    schemas.py                 Request and response bodies
tests/                         Unit tests (no network, no model download)
```

## Checks

Lint, format and tests must pass before every push.

```bash
make check
```
