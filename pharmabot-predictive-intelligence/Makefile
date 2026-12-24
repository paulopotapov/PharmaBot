.PHONY: help env build up up-observability down reset logs test benchmarks docs test-integration lint cad train k8s-up k8s-open k8s-observe k8s-down gcp-up gcp-down demo app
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
up-observability: env  ## The same with Grafana on :3000, Prometheus on :9090 and Jaeger on :16686
	OTLP_ENDPOINT=http://jaeger:4318 $(COMPOSE) --profile observability up -d --build
	@grep OPERATOR_PASSWORD infrastructure/.env
down:            ## Stop the platform and keep its data
	$(COMPOSE) --profile observability down
reset:           ## Stop the platform and DELETE its data, needed when coming from version 1
	$(COMPOSE) --profile observability down --volumes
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
NETWORKS = lstm lstm_physics gru tcn transformer survival
OTHERS = age weibull ridge random_forest gbm autoencoder
TRAIN = cd machine-learning && OMP_NUM_THREADS=1 xargs -P $(JOBS) -L 1 ../$(PY) -m pharmabot_ml.cli train
JOBS ?= 4
train: .venv     ## Retrain every shipped model (about 45 minutes on 4 cores)
	printf '%s\n' $(NETWORKS) $(OTHERS) | ($(TRAIN))
	printf '%s\n' ensemble hybrid | ($(TRAIN))
	for s in 1 2; do for m in $(NETWORKS); do echo "$$m --seed $$s"; done; done | ($(TRAIN))
	cd machine-learning && ../$(PY) -m pharmabot_ml.cli bundle
benchmarks: .venv  ## Measure the shipped models again (about 20 minutes)
	for b in conditions speed explanations policies bundle; do $(PY) benchmarks/evaluate_models.py $$b || exit 1; done
docs: .venv      ## Refresh the API description and every table in README.md and docs/
	$(PY) benchmarks/export_openapi.py
	$(PY) benchmarks/report.py

k8s-up: build    ## Install on a local kind cluster with autoscaling
	./infrastructure/k8s/up.sh
k8s-open:        ## Open the cluster's interface on http://localhost:8080
	kubectl --context kind-pharmabot -n pharmabot port-forward svc/frontend 8080:80
k8s-observe:     ## Open Grafana on http://localhost:3000, after OBSERVABILITY=1 make k8s-up
	kubectl --context kind-pharmabot -n pharmabot port-forward svc/grafana 3000:3000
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
