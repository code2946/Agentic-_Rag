.PHONY: help up down logs ps build seed ingest test lint fmt shell clean

help:
	@echo "Targets:"
	@echo "  up       - start the full stack (postgres, opensearch, redis, app)"
	@echo "  down     - stop and remove containers"
	@echo "  logs     - tail app logs"
	@echo "  build    - rebuild app image"
	@echo "  seed     - ingest ~30 demo papers (cs.AI, last 7d)"
	@echo "  ingest   - run full ingestion: make ingest CATEGORY=cs.CL MAX=50"
	@echo "  test     - run unit tests"
	@echo "  lint     - ruff check"
	@echo "  fmt      - ruff format"

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f app

ps:
	docker compose ps

build:
	docker compose build app

seed:
	docker compose exec app python -m agentic_rag.ingest --category cs.AI --max 30

CATEGORY ?= cs.AI
MAX ?= 30
ingest:
	docker compose exec app python -m agentic_rag.ingest --category $(CATEGORY) --max $(MAX)

test:
	python -m pytest

lint:
	python -m ruff check src tests

fmt:
	python -m ruff format src tests

shell:
	docker compose exec app /bin/bash

clean:
	docker compose down -v
