.PHONY: help install dagster mlflow api check-xgboost check-env clean test lint format dg

LIBOMP_PATH := /opt/homebrew/opt/libomp/lib

help:
	@echo "Available commands:"
	@echo "  make install        Install project dependencies"
	@echo "  make dagster        Start Dagster development server"
	@echo "  make mlflow         Start MLflow UI on port 5000"
	@echo "  make api            Start FastAPI app on port 8001"
	@echo "  make check-xgboost  Check whether XGBoost can be imported"
	@echo "  make check-env      Check required environment variables"
	@echo "  make test           Run tests"
	@echo "  make lint           Run ruff lint checks"
	@echo "  make format         Format code with ruff"
	@echo "  make clean          Remove generated local outputs and caches"


install:
	uv sync

dagster:
	DYLD_LIBRARY_PATH=$(LIBOMP_PATH):$$DYLD_LIBRARY_PATH uv run dg dev

dg: dagster

mlflow:
	uv run mlflow ui --port 5000

api:
	DYLD_LIBRARY_PATH=$(LIBOMP_PATH):$$DYLD_LIBRARY_PATH uv run uvicorn challenge.api.main:app --reload --port 8001

check-xgboost:
	DYLD_LIBRARY_PATH=$(LIBOMP_PATH):$$DYLD_LIBRARY_PATH uv run python -c "from xgboost import XGBRegressor; print('xgboost ok')"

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

format:
	uv run ruff format .

clean:
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf __pycache__
	rm -rf src/**/__pycache__
	rm -rf tests/**/__pycache__
	rm -f data/raw/ingested_data.csv