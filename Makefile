.PHONY: help install dagster mlflow api lakefs-start lakefs-stop clean test format dg notebook

LIBOMP_PATH := $(shell brew --prefix libomp)/lib

LAKEFS_CONTAINER := lakefs
LAKEFS_IMAGE := treeverse/lakefs:latest
LAKEFS_PORT := 8000
LAKEFS_SECRET ?= local-dev-secret

MLFLOW_DB=sqlite:////Users/XiaojunHuang/Desktop/mlchallenge/mlflow.db
MLFLOW_HOST=127.0.0.1
MLFLOW_PORT=5000

mlflow:
	mlflow server \
		--backend-store-uri $(MLFLOW_DB) \
		--host $(MLFLOW_HOST) \
		--port $(MLFLOW_PORT)

help:
	@echo "Available commands:"
	@echo "  make install        Install project dependencies"
	@echo "  make dagster        Start Dagster development server"
	@echo "  make mlflow         Start MLflow UI on port 5000"
	@echo "  make api            Start FastAPI app on port 8001"
	@echo "  make lakefs-start   Start lakeFS with Podman on port 8000"
	@echo "  make lakefs-stop    Stop lakeFS container"
	@echo "  make notebook       Start Jupyter Notebook"
	@echo "  make check-env 	 Check required environment variables"
	@echo "  make test           Run tests"
	@echo "  make lint           Run ruff lint checks"
	@echo "  make clean          Remove generated local outputs and caches"


install:
	uv sync

dagster:
	uv run mlflow ui --host 127.0.0.1 --port 5000 & \
	sleep 3; \
	DYLD_LIBRARY_PATH=$$(brew --prefix libomp)/lib:$$DYLD_LIBRARY_PATH uv run dg dev

dg: dagster

dg-stop:
	-@pkill -f "dg dev" || true
	-@pkill -f "dagster dev" || true

# mlflow:
# 	uv run mlflow ui --port 5000

api:
	DYLD_LIBRARY_PATH=$(LIBOMP_PATH):$$DYLD_LIBRARY_PATH \
	uv run uvicorn challenge.api.main:app --reload --port 8001


lakefs-start:
	@podman machine start 2>/dev/null || true
	@if podman ps -a --format "{{.Names}}" | grep -q "^$(LAKEFS_CONTAINER)$$"; then \
		echo "Starting existing lakeFS container..."; \
		podman start $(LAKEFS_CONTAINER); \
	else \
		echo "Creating and starting lakeFS container..."; \
		podman run -d \
			--name $(LAKEFS_CONTAINER) \
			--pull=always \
			-p $(LAKEFS_PORT):8000 \
			-e LAKEFS_AUTH_ENCRYPT_SECRET_KEY="$(LAKEFS_SECRET)" \
			$(LAKEFS_IMAGE) \
			run --local-settings; \
	fi
	@echo "lakeFS should be available at http://localhost:$(LAKEFS_PORT)"

lakefs-stop:
	@podman stop $(LAKEFS_CONTAINER) || true

notebook:
	uv run jupyter notebook

check-env:
	@echo "Checking required environment variables..."
	@test -f .env || (echo ".env file not found" && exit 1)
	@grep -q "^RAW_DATA_FOLDER=" .env || (echo "RAW_DATA_FOLDER is missing in .env" && exit 1)
	@grep -q "^INGESTED_DATA_DIR=" .env || (echo "INGESTED_DATA_DIR is missing in .env" && exit 1)
	@echo ".env looks OK"

test:
	uv run pytest

lint:
	uv run ruff check .

clean:
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf __pycache__
	rm -rf src/**/__pycache__
	rm -rf tests/**/__pycache__
	rm -f data/processed/*