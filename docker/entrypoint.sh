#!/usr/bin/env bash
set -euo pipefail

echo "[entrypoint] waiting for dependencies..."
python -m scripts.wait_for_services

echo "[entrypoint] initialising database schema..."
python -m agentic_rag.db.init_db

echo "[entrypoint] ensuring opensearch index exists..."
python -m agentic_rag.search.bootstrap

echo "[entrypoint] launching gradio in background..."
python -m agentic_rag.ui.gradio_app &

echo "[entrypoint] launching FastAPI..."
exec uvicorn agentic_rag.main:app --host 0.0.0.0 --port 8000
