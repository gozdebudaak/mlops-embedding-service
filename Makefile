.PHONY: help data embed train pipeline promote mlflow-ui serve parity image run-image \
	cluster cluster-registry cluster-load deploy rollback model-version forward monitoring metrics-server prometheus grafana loadtest loadtest-ramp undeploy cluster-delete \
	aws-credentials tf-init tf-plan tf-apply tf-destroy aws-leftovers eks-kubeconfig image-push publish serve-released \
	dbx-credentials dbx-products dbx-probe dbx-embed dbx-parity dbx-train dbx-promote dbx-model dbx-validate dbx-plan dbx-deploy dbx-run dbx-results dbx-serving dbx-predict dbx-sql benchmark dbx-benchmark lint format test check

help: ## Show the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-17s %s\n", $$1, $$2}'

data: ## Step 1: download the pinned dataset and write data/products.parquet
	uv run python -m embedding_service.pipeline.prepare_data

embed: ## Step 2: batch embedding job over the catalog
	uv run python -m embedding_service.pipeline.embed_catalog

train: ## Step 3: train and register the category classifier
	uv run python -m embedding_service.pipeline.train_classifier

pipeline: data embed train ## Run steps 1 to 3 in order

promote: ## Point the "champion" alias at the candidate version, or at VERSION
	uv run python -m embedding_service.pipeline.promote $(if $(VERSION),--version $(VERSION))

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
# content for ever. When the working tree has changes that are not committed,
# "-dirty-" and a hash of those changes are added: such an image cannot be
# traced back to a commit, and two different sets of changes must not share
# a tag.
GIT_CHANGES := $(shell test -z "$$(git status --porcelain)" || (git diff HEAD; git ls-files --others --exclude-standard -z | xargs -0 cat) | shasum | cut -c1-7)
IMAGE_TAG ?= $(shell git rev-parse --short HEAD)$(if $(GIT_CHANGES),-dirty-$(GIT_CHANGES))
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

# Two clusters can be the target of the commands below: the local one (kind,
# the default) and the one on AWS ("make deploy ON=aws"). Every command names
# its kubectl context, "kind-" plus the cluster name or "eks-embedding", so
# that nothing is ever sent to a cluster that kubectl happens to point at.
ON ?= local
CLUSTER ?= embedding
ifeq ($(ON),aws)
CONTEXT = $(EKS_CONTEXT)
else ifeq ($(ON),local)
CONTEXT = kind-$(CLUSTER)
else
$(error ON is "$(ON)": it must be "local" or "aws")
endif
KUBECTL = kubectl --context $(CONTEXT)

cluster: ## Create the local Kubernetes cluster (kind, three nodes)
	kind create cluster --name $(CLUSTER) --config k8s/kind-cluster.yaml --wait 120s
	$(KUBECTL) wait --for=condition=Ready nodes --all --timeout=120s
	$(KUBECTL) get nodes
	$(MAKE) cluster-registry

# The registry runs on the laptop. This creates the namespace of the project
# and a Service named "mlflow" in it, so that pods can call the registry by a
# name that belongs to the cluster.
cluster-registry: ## Give the MLflow server on the laptop a name in the cluster
	$(KUBECTL) apply -f k8s/namespace.yaml -f k8s/mlflow-external.yaml

# There is no registry yet, so the image is copied into the image store of
# each worker node. Pods never run on the control-plane node.
cluster-load: ## Copy the image to the worker nodes of the local cluster
	kind load docker-image $(IMAGE) --name $(CLUSTER) \
		--nodes $(CLUSTER)-worker,$(CLUSTER)-worker2

# A Helm release: the chart rendered with a set of values, installed under a
# name. "upgrade --install" creates the release or changes it, so the same
# command serves the first deploy and every later one. The image tag is the
# one value that is always passed in: "make deploy IMAGE_TAG=32ff1f4" deploys
# the image of that commit, which must be on the nodes ("make cluster-load").
# "--wait" returns when the new pods are ready, or fails after the timeout;
# "--rollback-on-failure" then puts the release back to its last good
# revision instead of leaving it half changed.
#
# The model version is the second value that is always passed in. Unless one
# is given ("make deploy MODEL_VERSION=3"), the registry is asked once, here,
# which version "champion" points to; the pods get the number.
#
# The ServiceMonitor (how Prometheus finds the pods) and the PrometheusRule
# (the alerts) are part of the release when the cluster knows those kinds of
# objects, that is after "make monitoring". In the same way the autoscaler is
# part of the release when the cluster offers the metrics API, that is after
# "make metrics-server".
#
# The chart is the same for both clusters; what differs is three values, and
# on AWS all three come from Terraform: where the image is pulled from (ECR,
# not the image store of the node), where the model is read from (S3, not the
# registry on the laptop) and which IAM role the pods ask for. The image of
# IMAGE_TAG must be in ECR ("make image-push") and the model version in S3
# ("make publish"). Both are checked before anything is sent to the cluster:
# a pod without its image or its model can never become ready, and without
# the check the deploy says so only after waiting 3 minutes for it. Applying
# the namespace again changes nothing.
RELEASE ?= embedding-service
CHART = charts/embedding-service
HELM = helm --kube-context $(CONTEXT) --namespace embedding
ifeq ($(ON),aws)
AWS_VALUES = --set image.repository=$(ECR_REPOSITORY) \
		--set model.store=$(MODEL_STORE) \
		--set serviceAccount.roleArn=$(MODEL_READER_ROLE)
endif
# One attempt and five seconds for that question: without them a registry
# that is not running keeps the command waiting for minutes.
ASK_REGISTRY = MLFLOW_HTTP_REQUEST_MAX_RETRIES=0 MLFLOW_HTTP_REQUEST_TIMEOUT=5 \
	uv run python -m embedding_service.pipeline.released_version 2>/dev/null
MODEL_VERSION ?= $(shell $(ASK_REGISTRY))
PROMETHEUS_OPERATOR ?= $(shell $(KUBECTL) get crd servicemonitors.monitoring.coreos.com >/dev/null 2>&1 && echo true || echo false)
AUTOSCALING ?= $(shell $(KUBECTL) get apiservice v1beta1.metrics.k8s.io >/dev/null 2>&1 && echo true || echo false)

deploy: ## Install or upgrade the Helm release of the service (ON=aws: in the cluster on AWS)
	@test -n "$(MODEL_VERSION)" || { echo 'No model version: the registry does not answer ("make mlflow-ui"). Or name one: make deploy MODEL_VERSION=3'; exit 1; }
	@test "$(ON)" != aws || test -n "$(MODEL_READER_ROLE)" || { echo 'Terraform knows no role for the pods: run "make tf-init", then "make tf-apply".'; exit 1; }
	@test "$(ON)" != aws || aws ecr describe-images --repository-name $(notdir $(ECR_REPOSITORY)) --region $(ECR_REGION) \
		--image-ids imageTag=$(IMAGE_TAG) >/dev/null 2>&1 || \
		{ echo 'No image with the tag "$(IMAGE_TAG)" in ECR: run "make image" and "make image-push" for that commit.'; exit 1; }
	@test "$(ON)" != aws || uv run python -m embedding_service.pipeline.published --store $(MODEL_STORE) --version $(MODEL_VERSION)
	$(KUBECTL) apply -f k8s/namespace.yaml
	$(HELM) upgrade --install $(RELEASE) $(CHART) \
		--set image.tag=$(IMAGE_TAG) \
		--set-string model.version=$(MODEL_VERSION) \
		$(AWS_VALUES) \
		--set metrics.serviceMonitor.enabled=$(PROMETHEUS_OPERATOR) \
		--set metrics.prometheusRule.enabled=$(PROMETHEUS_OPERATOR) \
		--set autoscaling.enabled=$(AUTOSCALING) \
		--wait --timeout 3m --rollback-on-failure

# Back to the revision before the last one: image, model version and settings
# as they were. Helm does not delete the revision that is taken back; it adds
# a new one with the old content, so "helm history" shows the release and the
# way back. Helm keeps the old revisions in the cluster, so the command asks
# nothing of the registry or of this repository. The pods it starts still
# load their model like every pod: from the registry, or on AWS from S3,
# where the folder of the old version is still there.
#
# It does not change the registry. "champion" still points to the version
# that was taken back, and the next "make deploy" would release it again.
# "make model-version" shows both numbers and says how to make them agree.
rollback: ## Put the release back to the revision before the last one
	$(HELM) rollback $(RELEASE) --wait --timeout 3m
	@$(MAKE) --no-print-directory model-version

model-version: ## Show the model version the pods run and the one "make deploy" would release
	@running=$$($(KUBECTL) -n embedding get deployment $(RELEASE) \
		-o jsonpath='{.spec.template.metadata.labels.model-version}'); \
	champion=$$($(ASK_REGISTRY)); \
	if test -z "$$champion"; then \
		echo "The pods run version $$running. The registry does not answer (\"make mlflow-ui\"), so \"champion\" is not known."; \
		exit 0; \
	fi; \
	echo "The pods run version $$running. \"champion\" in the registry is version $$champion."; \
	if test "$$running" != "$$champion"; then \
		echo "They differ: the next \"make deploy\" releases version $$champion."; \
		echo "To stay on version $$running: make promote VERSION=$$running"; \
	fi

# The Service has an address inside the cluster only. This opens a tunnel
# from the laptop to it through the API server: good for a look, not a way to
# serve or to load-test.
forward: ## Reach the service in the cluster on http://127.0.0.1:8000
	$(KUBECTL) -n embedding port-forward service/embedding-service 8000:80

# Prometheus and Grafana, from the community chart "kube-prometheus-stack"
# with most of its parts switched off (k8s/monitoring-values.yaml). The same
# values serve both clusters: the dashboard and the alerts of the service
# then read the same series in both. The chart version is pinned: the same command
# installs the same thing next month. It lives in a namespace of its own, so
# removing it ("helm uninstall monitoring -n monitoring") touches nothing of
# the service.
MONITORING_CHART_VERSION ?= 94.5.0

monitoring: ## Install Prometheus and Grafana in the cluster (namespace "monitoring")
	helm --kube-context $(CONTEXT) upgrade --install monitoring kube-prometheus-stack \
		--repo https://prometheus-community.github.io/helm-charts \
		--version $(MONITORING_CHART_VERSION) \
		--namespace monitoring --create-namespace \
		--values k8s/monitoring-values.yaml \
		--wait --timeout 5m

# The source of "how much CPU does each pod use right now" for the
# autoscaler and for "kubectl top" (k8s/metrics-server-values.yaml). It
# belongs to the cluster, not to the service, so it is installed into
# kube-system, once.
#
# The values file holds one setting, and it is for kind alone: do not check
# the certificates of the kubelets. On AWS the chart is installed as it is,
# and the certificates are checked.
METRICS_SERVER_CHART_VERSION ?= 3.14.0
ifeq ($(ON),local)
METRICS_SERVER_VALUES = --values k8s/metrics-server-values.yaml
endif

metrics-server: ## Install metrics-server in the cluster (needed by the autoscaler)
	helm --kube-context $(CONTEXT) upgrade --install metrics-server metrics-server \
		--repo https://kubernetes-sigs.github.io/metrics-server/ \
		--version $(METRICS_SERVER_CHART_VERSION) \
		--namespace kube-system \
		$(METRICS_SERVER_VALUES) \
		--wait --timeout 3m

prometheus: ## Reach Prometheus in the cluster on http://127.0.0.1:9090
	$(KUBECTL) -n monitoring port-forward service/monitoring-prometheus 9090:9090

grafana: ## Reach Grafana in the cluster on http://127.0.0.1:3000
	$(KUBECTL) -n monitoring port-forward service/monitoring-grafana 3000:80

# A load test from inside the cluster: k6 runs as a Job in the namespace
# "loadtest" and calls the Service of the embedding service by name. The
# scripts and the settings of the run are written into two ConfigMaps, then
# the Job is created and its output is shown until it ends. The target fails
# if the run missed a service level objective (loadtest/slo.js).
#   make loadtest RATE=40 DURATION=2m
#   make loadtest RATE=40 ENDPOINT=/similar
#   make loadtest-ramp PEAK=160 RAMP=3m HOLD=5m
RATE ?= 20
DURATION ?= 1m
START ?= 20
PEAK ?= 100
RAMP ?= 2m
HOLD ?= 2m
ENDPOINT ?= /predict
TEXTS ?= full
LOADTEST_SCRIPT ?= constant-rate.js
KUBECTL_LOADTEST = $(KUBECTL) --namespace loadtest

loadtest: ## Send RATE requests per second to the service for DURATION, from inside the cluster
	$(KUBECTL) apply -f k8s/loadtest-namespace.yaml
	$(KUBECTL_LOADTEST) create configmap k6-scripts --from-file=loadtest/ \
		--dry-run=client -o yaml | $(KUBECTL_LOADTEST) apply -f -
	$(KUBECTL_LOADTEST) create configmap k6-run \
		--from-literal=SCRIPT=$(LOADTEST_SCRIPT) --from-literal=ENDPOINT=$(ENDPOINT) \
		--from-literal=TEXTS=$(TEXTS) \
		--from-literal=RATE=$(RATE) --from-literal=DURATION=$(DURATION) \
		--from-literal=START=$(START) --from-literal=PEAK=$(PEAK) \
		--from-literal=RAMP=$(RAMP) --from-literal=HOLD=$(HOLD) \
		--dry-run=client -o yaml | $(KUBECTL_LOADTEST) apply -f -
	@job=$$($(KUBECTL) create -f k8s/loadtest-job.yaml -o name) && echo "$$job" && \
		for second in $$(seq 180); do \
			$(KUBECTL_LOADTEST) logs $$job >/dev/null 2>&1 && break; sleep 1; \
		done && \
		$(KUBECTL_LOADTEST) logs --follow $$job | grep -v 'msg="Request Failed"' && \
		for second in $$(seq 30); do \
			code=$$($(KUBECTL_LOADTEST) get pods -l batch.kubernetes.io/job-name=$$(basename $$job) \
				-o jsonpath='{.items[0].status.containerStatuses[0].state.terminated.exitCode}'); \
			test -n "$$code" && break; sleep 1; \
		done && \
		if test "$$code" = 0; then echo "The run kept the service level objectives."; \
		elif test "$$code" = 99; then echo "The run missed a service level objective (loadtest/slo.js)."; exit 1; \
		else echo "k6 ended with exit code $$code."; exit 1; fi

# The same Job with another script: from START requests per second up to
# PEAK within RAMP, PEAK for HOLD, and down again.
loadtest-ramp: LOADTEST_SCRIPT = ramp.js
loadtest-ramp: loadtest ## Grow the traffic from START to PEAK requests per second, hold it, and let it fall

# The way down for the cluster on AWS starts here, not at "make tf-destroy".
# Terraform deletes what it created. A Service of type LoadBalancer or a
# PersistentVolumeClaim makes the cluster create a load balancer or a disk
# in AWS that Terraform has never heard of: deleting the cluster does not
# delete them, they go on costing money, and the load balancer sits in the
# VPC and keeps Terraform from deleting it. Removing the releases while the
# cluster is alive lets the cluster take back what it created. The two lists
# at the end must be empty before the cluster goes.
undeploy: ## Remove the three Helm releases from the cluster and show what would outlive it
	$(HELM) uninstall embedding-service --ignore-not-found --wait --timeout 3m
	helm --kube-context $(CONTEXT) --namespace monitoring uninstall monitoring --ignore-not-found --wait --timeout 3m
	helm --kube-context $(CONTEXT) --namespace kube-system uninstall metrics-server --ignore-not-found --wait --timeout 3m
	@echo "Services with a load balancer (expected: none):"
	@$(KUBECTL) get services --all-namespaces --field-selector spec.type=LoadBalancer
	@echo "Volumes (expected: none):"
	@$(KUBECTL) get persistentvolumes

cluster-delete: ## Delete the local cluster and everything in it
	kind delete cluster --name $(CLUSTER)

# ---- AWS (stage 4)
#
# Terraform and the AWS CLI take their credentials from the environment:
#   export AWS_PROFILE=<your profile>    (and "aws sso login" if it uses SSO)
# Nothing in this file names a profile or an account.
TF = terraform -chdir=infra/terraform

# The account the credentials belong to; empty when there are none.
AWS_ACCOUNT = $(shell aws sts get-caller-identity --query Account --output text 2>/dev/null)

# The bucket is created by infra/terraform/bootstrap, which builds the same
# name; change both together.
TF_STATE_BUCKET = embedding-service-tfstate-$(AWS_ACCOUNT)

# Every target that talks to AWS checks this first. "export" holds for one
# terminal only, so a new terminal has no profile, and without this check the
# targets below would report what they could not read (no cluster, no bucket)
# instead of why.
aws-credentials:
	@test -n "$(AWS_ACCOUNT)" || { echo 'No AWS credentials in this terminal. Run "export AWS_PROFILE=<your profile>", and "aws sso login" if the sign-in has expired.'; exit 1; }

# With ON=aws, kubectl and helm sign in to the cluster through the AWS CLI,
# so every target needs the credentials, not only the ones named "tf-".
ifeq ($(ON),aws)
ifeq ($(AWS_ACCOUNT),)
$(error No AWS credentials in this terminal. Run "export AWS_PROFILE=<your profile>", and "aws sso login" if the sign-in has expired)
endif
endif

# Needed once per checkout, and again when the providers or the backend
# change. It downloads the providers and tells Terraform where the state is.
tf-init: aws-credentials ## Connect the Terraform project to its state in S3
	$(TF) init -backend-config="bucket=$(TF_STATE_BUCKET)"

tf-plan: aws-credentials ## Show what Terraform would change in AWS (changes nothing)
	$(TF) plan

# Terraform shows the plan again and waits for "yes" before it does anything.
tf-apply: aws-credentials ## Create or change the AWS resources (asks before it does)
	$(TF) apply

# Run "make undeploy ON=aws" first, and "make aws-leftovers" afterwards. The
# model bucket and the image repository go too, with their content
# (force_destroy, force_delete): both can be filled again from this
# repository with "make publish" and "make image-push". The bucket of the
# Terraform state belongs to infra/terraform/bootstrap and stays.
tf-destroy: aws-credentials ## Delete every AWS resource of the main configuration (asks before it does)
	$(TF) destroy

# "Destroy complete" is Terraform's answer about what Terraform created. This
# asks AWS instead: by name, by tag and by what still sits in the VPC. It
# does not read the Terraform outputs, which are empty after a destroy.
aws-leftovers: aws-credentials ## List what the project still has in AWS (after "make tf-destroy": nothing)
	@sh infra/aws-leftovers.sh

# kubectl finds a cluster through a "context" in ~/.kube/config: an address, a
# way to sign in and a name. This writes the context of the cluster on AWS,
# named "eks-embedding", next to the ones that are there. Signing in is done
# by the AWS CLI with the current credentials each time kubectl runs, so the
# file holds no password and no token.
#
# The command also makes the new context the current one. Every kubectl and
# helm command of this Makefile names its context, so nothing here depends on
# which one is current.
EKS_CONTEXT = eks-embedding
EKS_CLUSTER = $(shell $(TF) output -raw cluster_name 2>/dev/null)

eks-kubeconfig: aws-credentials ## Add the cluster on AWS to ~/.kube/config as the context "eks-embedding"
	@test -n "$(EKS_CLUSTER)" || { echo 'Terraform knows no cluster: run "make tf-init", then "make tf-apply".'; exit 1; }
	aws eks update-kubeconfig --name $(EKS_CLUSTER) --region $(ECR_REGION) --alias $(EKS_CONTEXT)

# The address of the repository comes from Terraform, which created it:
# <account>.dkr.ecr.<region>.amazonaws.com/embedding-service. The part before
# the "/" is the registry that docker signs in to.
ECR_REPOSITORY = $(shell $(TF) output -raw ecr_repository_url 2>/dev/null)
ECR_REGISTRY = $(firstword $(subst /, ,$(ECR_REPOSITORY)))
ECR_REGION = $(shell $(TF) output -raw region 2>/dev/null)

# The image is the one "make image" built, under a second name: a registry
# is part of an image's name, and "docker push" sends an image to the
# registry its name says.
#
# Only an image built from a commit is pushed. A "-dirty-" tag names changes
# that exist on one laptop only, and the registry is what the cluster runs.
#
# The password for the registry is a token that AWS makes from the current
# credentials; it is valid for 12 hours and is piped to docker, never shown.
image-push: aws-credentials ## Push the image of this commit to the registry on AWS (ECR)
	@test -n "$(ECR_REPOSITORY)" || { echo 'Terraform knows no image repository: run "make tf-init", then "make tf-apply".'; exit 1; }
	@case "$(IMAGE_TAG)" in *-dirty-*) echo 'The working tree has uncommitted changes ($(IMAGE_TAG)). Commit first, then "make image image-push".'; exit 1;; esac
	aws ecr get-login-password --region $(ECR_REGION) | docker login --username AWS --password-stdin $(ECR_REGISTRY)
	docker tag $(IMAGE) $(ECR_REPOSITORY):$(IMAGE_TAG)
	docker push $(ECR_REPOSITORY):$(IMAGE_TAG)

# The bucket of the released models, also from Terraform. A model version is
# one folder in it: releases/<model name>/<version>/.
MODEL_BUCKET = $(shell $(TF) output -raw model_bucket 2>/dev/null)
MODEL_STORE = s3://$(MODEL_BUCKET)/releases

# The role the pods of the service read that bucket with (infra/terraform/
# irsa.tf). "make deploy ON=aws" writes its name on their service account.
MODEL_READER_ROLE = $(shell $(TF) output -raw model_reader_role_arn 2>/dev/null)

# The registry stays on the laptop; the cluster never calls it. Publishing
# copies one version out of it: the classifier, the catalog it was trained on
# and a list of the files with their checksums. A version is published once;
# running this again for the same version changes nothing.
publish: aws-credentials ## Copy a model version from the registry to S3: the champion, or VERSION=4 (needs "make mlflow-ui")
	@test -n "$(MODEL_BUCKET)" || { echo 'Terraform knows no model bucket: run "make tf-init", then "make tf-apply".'; exit 1; }
	uv run python -m embedding_service.pipeline.publish --store $(MODEL_STORE) $(if $(VERSION),--version $(VERSION))

# The same service as "make serve", started the way a pod on AWS starts it:
# with the address of the store and a version number, and without a registry.
# The version is named here and not looked up, because looking it up is the
# one thing that needs the registry.
serve-released: aws-credentials ## Run the service with a model from S3, no registry: make serve-released VERSION=3
	@test -n "$(VERSION)" || { echo 'Name the version: make serve-released VERSION=3'; exit 1; }
	@test -n "$(MODEL_BUCKET)" || { echo 'Terraform knows no model bucket: run "make tf-init", then "make tf-apply".'; exit 1; }
	MODEL_STORE=$(MODEL_STORE) MODEL_VERSION=$(VERSION) \
		uv run uvicorn embedding_service.service.app:app --host 127.0.0.1 --port 8000

# Databricks: which workspace and which sign-in comes from a CLI profile, as
# AWS_PROFILE does for AWS. The profile holds no token (see README, "Setup").
DATABRICKS_PROFILE ?= embedding-service
# SCHEMA names a schema other than the one of params.yaml, as a target of the
# bundle has one of its own: make dbx-products SCHEMA=embedding_service_dev
SCHEMA ?=
DBX = DATABRICKS_CONFIG_PROFILE=$(DATABRICKS_PROFILE) $(if $(SCHEMA),EMBEDDING_SERVICE_SCHEMA=$(SCHEMA)) uv run python -m

dbx-credentials:
	@databricks current-user me --profile $(DATABRICKS_PROFILE) >/dev/null 2>&1 || { echo 'No Databricks session: run "databricks auth login --profile $(DATABRICKS_PROFILE)".'; exit 1; }

dbx-products: dbx-credentials ## Load data/products.parquet into the Delta table in Unity Catalog (same content: no new version)
	$(DBX) embedding_service.pipeline.products_table

dbx-probe: dbx-credentials ## Run jobs/probe.py once on serverless compute: machine, libraries, reachable hosts
	@$(DBX) embedding_service.pipeline.probe_compute

dbx-embed: dbx-credentials ## Run the embedding job once on serverless compute (same input: nothing is embedded again; VERIFY=1 compares a sample with the stored vectors)
	@$(DBX) embedding_service.pipeline.embed_on_databricks $(if $(VERIFY),--verify)

dbx-train: dbx-credentials ## Train the classifier once on serverless compute and register it in Unity Catalog (same input: no new version)
	@$(DBX) embedding_service.pipeline.train_on_databricks

dbx-promote: dbx-credentials ## Point "champion" at the candidate version in Unity Catalog, or at VERSION
	@$(DBX) embedding_service.pipeline.promote_on_databricks $(if $(VERSION),--version $(VERSION))

dbx-model: dbx-credentials ## Show the versions of the model in Unity Catalog and its aliases
	@$(DBX) embedding_service.pipeline.promote_on_databricks --show

# The bundle: databricks.yml deployed with the CLI. The workspace comes from
# the profile; whether the tree was clean at deploy time goes onto the model.
# BUNDLE_TARGET picks the target: dev (a schema of its own, a sample of the
# products) or prod: make dbx-plan BUNDLE_TARGET=prod
BUNDLE_TARGET ?= dev
GIT_DIRTY = $(shell test -z "$$(git status --porcelain)" && echo false || echo true)
BUNDLE = DATABRICKS_CONFIG_PROFILE=$(DATABRICKS_PROFILE) databricks bundle
BUNDLE_FLAGS = --target $(BUNDLE_TARGET) --var="git_dirty=$(GIT_DIRTY)"

dbx-validate: dbx-credentials ## Check databricks.yml against the workspace (deploys nothing; a first check of a target leaves an empty folder)
	@$(BUNDLE) validate $(BUNDLE_FLAGS)

dbx-plan: dbx-credentials ## Show what "make dbx-deploy" would create, change or delete (deploys nothing; a first plan of a target leaves empty folders)
	@$(BUNDLE) plan $(BUNDLE_FLAGS)

dbx-deploy: dbx-credentials ## Copy the code to the workspace and create or update the pipeline job
	@$(BUNDLE) deploy $(BUNDLE_FLAGS)

dbx-serving: dbx-credentials ## Show which model version the serving endpoint serves and whether it is up (changes nothing)
	@$(DBX) embedding_service.pipeline.serving_status

dbx-predict: dbx-credentials ## Ask the serving endpoint for categories, compare with the same model on the laptop, time the requests (wakes the endpoint)
	@$(DBX) embedding_service.pipeline.ask_endpoint

dbx-results: dbx-credentials ## Print what each task of the pipeline job did in its last run, whoever or whatever started it
	@$(DBX) embedding_service.pipeline.pipeline_results --target $(BUNDLE_TARGET)

dbx-run: dbx-credentials ## Run the deployed pipeline job now, wait, and print what each task did
	@$(BUNDLE) run pipeline $(BUNDLE_FLAGS)
	@$(DBX) embedding_service.pipeline.pipeline_results --target $(BUNDLE_TARGET)

benchmark: ## Measure how fast this machine embeds 500 products with 1, 2, 4 ... threads
	@uv run python -m embedding_service.benchmark

dbx-benchmark: dbx-credentials ## Measure the same on serverless compute (one run, writes to no table) and compare with the laptop
	@$(DBX) embedding_service.pipeline.benchmark_on_databricks

dbx-parity: dbx-credentials ## Compare the vectors made on Databricks with the ones made on the laptop (needs "make embed")
	@test -f artifacts/catalog/embeddings.npy || { echo 'No vectors from the laptop: run "make embed" (needs "make mlflow-ui").'; exit 1; }
	@$(DBX) embedding_service.pipeline.compare_embeddings

# The statement reaches the program through the environment, not through the
# shell, so quotes inside it need no escaping.
dbx-sql: export SQL_STATEMENT = $(Q)
dbx-sql: dbx-credentials ## Run one SQL statement on the SQL warehouse: make dbx-sql Q="SELECT 1"
	@$(DBX) embedding_service.lakehouse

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
	helm lint $(CHART) --set image.tag=lint --set-string model.version=1 \
		--set metrics.serviceMonitor.enabled=true --set metrics.prometheusRule.enabled=true \
		--set autoscaling.enabled=true --quiet
	terraform fmt -check -recursive infra/terraform
