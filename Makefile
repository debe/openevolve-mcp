PY ?= python3
PIP := $(PY) -m pip

.PHONY: install test test-unit test-integration lint format run clean

install:
	$(PIP) install -e '.[dev]'

test:
	$(PY) -m pytest tests -q

test-unit:
	$(PY) -m pytest tests/unit -q

test-integration:
	$(PY) -m pytest tests/integration -q

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m black src tests

run:
	$(PY) -m openevolve_mcp

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
