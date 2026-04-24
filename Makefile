.PHONY: install install-dev lint test up down clean load results dashboards

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

lint:
	ruff check src tests

test:
	pytest

up:
	docker compose up -d redpanda postgres api spark prometheus grafana
	@echo "Stack up. Waiting for health..."
	@sleep 3
	@docker compose ps

load:
	docker compose --profile load up -d generator
	@echo "Generator started. Watch: docker logs -f ab-generator"

results:
	@curl -s http://localhost:8000/results/checkout_button_v1 | python3 -m json.tool || echo "API not ready"

dashboards:
	@echo "Grafana:    http://localhost:3000  (anon admin)"
	@echo "Prometheus: http://localhost:9090"
	@echo "API docs:   http://localhost:8000/docs"
	@echo "Postgres:   localhost:5433 (ab/ab/ab)"

down:
	docker compose --profile load down

clean:
	docker compose --profile load down -v
	rm -rf .pytest_cache .ruff_cache

.DEFAULT_GOAL := help

help:
	@echo "install     - runtime deps"
	@echo "install-dev - runtime + dev deps (pyspark, pytest, ruff)"
	@echo "test        - run unit tests (no docker required)"
	@echo "lint        - ruff check"
	@echo "up          - bring the whole stack up"
	@echo "load        - start the synthetic event generator"
	@echo "results     - hit /results and pretty-print"
	@echo "dashboards  - URLs for UIs"
	@echo "down        - stop containers"
	@echo "clean       - stop containers and wipe volumes"
