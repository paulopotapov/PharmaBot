.PHONY: help env build up down logs test test-integration lint cad train k8s-up k8s-open k8s-down gcp-up gcp-down demo app
COMPOSE = docker compose --project-directory infrastructure -f infrastructure/compose.yaml
PY ?= .venv/bin/python

help:            ## Show this list
	@grep -E '^[a-z0-9-]+: .*##|^[a-z0-9-]+: +##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 20

env:             ## Create infrastructure/.env with random passwords
	@./infrastructure/make-env.sh
build: env       ## Build all container images
	$(COMPOSE) build
up: env          ## Start the platform on http://localhost:8080
	$(COMPOSE) up -d --build
	@grep OPERATOR_PASSWORD infrastructure/.env
down:            ## Stop the platform and keep its data
	$(COMPOSE) down
logs:            ## Follow the logs
	$(COMPOSE) logs -f --tail 20

.venv: pyproject.toml
	python3 -m venv .venv
	$(PY) -m pip install -q -e ".[backend,training,cad,dev]" -c infrastructure/docker/constraints.txt
	@touch .venv
test: .venv      ## Unit tests and model quality tests
	$(PY) -m pytest -q
	cd frontend && npm ci --silent && npm test
test-integration: .venv  ## End-to-end tests against the running platform
	$(PY) -m pytest -q -m integration
lint: .venv      ## Static checks
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
	cd frontend && npm run typecheck

cad: .venv       ## Rebuild the STEP and GLB files
	$(PY) cad-models/build_robot.py
NETWORKS = lstm lstm_physics transformer
train: .venv     ## Retrain every shipped model (about 15 minutes on 4 cores)
	cd machine-learning && for m in $(NETWORKS); do ../$(PY) -m pharmabot_ml.cli train $$m & done; wait
	cd machine-learning && for m in age ridge gbm autoencoder ensemble hybrid; do ../$(PY) -m pharmabot_ml.cli train $$m || exit 1; done
	cd machine-learning && ../$(PY) -m pharmabot_ml.cli bundle

k8s-up: build    ## Install on a local kind cluster with autoscaling
	./infrastructure/k8s/up.sh
k8s-open:        ## Open the cluster's interface on http://localhost:8080
	kubectl --context kind-pharmabot -n pharmabot port-forward svc/frontend 8080:80
k8s-down:        ## Delete the kind cluster
	kind delete cluster --name pharmabot
gcp-up:          ## Install on Google Kubernetes Engine (asks first, costs credit)
	./infrastructure/gcp/up.sh
gcp-down:        ## Delete everything gcp-up created
	./infrastructure/gcp/down.sh
demo:            ## Build the static demo from frontend/public/recording.json
	cd frontend && npm ci && npm run build:demo
app:             ## Build the Mac application in desktop/out
	cd desktop && npm ci && npm run build
