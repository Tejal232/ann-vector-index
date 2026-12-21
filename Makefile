PY ?= python

.PHONY: install install-dev test cov lint format typecheck run compose-up compose-test bench faiss clean

install:
	$(PY) -m pip install -r requirements.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt

# Plain test run (no coverage flags in addopts -- see pyproject).
test:
	$(PY) -m pytest -q

# Coverage lives ONLY here, as a Makefile target (never in pytest addopts).
cov:
	$(PY) -m pytest -q --cov=ann_vector_index --cov-report=term-missing --cov-report=xml

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m ruff format src tests

typecheck:
	$(PY) -m mypy src/ann_vector_index

run:
	$(PY) -m uvicorn ann_vector_index.api:app --host 0.0.0.0 --port 8000

compose-up:
	docker compose up --build api

compose-test:
	docker compose --profile test run --rm tests

bench:
	$(PY) -m ann_vector_index.bench_cli --n 5000 --dim 32 --queries 100 --k 10

faiss:
	$(PY) -m pip install faiss-cpu && $(PY) -c "from ann_vector_index.bench import report" || echo "faiss optional"

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache __pycache__ _tmp_persist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .coverage htmlcov coverage.xml
