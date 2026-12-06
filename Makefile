.PHONY: up down logs test test-backend test-frontend

# Override on Windows, e.g. `make test-backend PYTHON=py -3.11`
PYTHON ?= python3

up:
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f

test: test-backend test-frontend

test-backend:
	cd backend && $(PYTHON) -m pytest

test-frontend:
	cd frontend && npm test

