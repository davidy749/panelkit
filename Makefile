.PHONY: install test lint format cov clean

install:
	pip install -e ".[dev]"

test:
	pytest

cov:
	pytest --cov=panelkit --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .
	mypy

format:
	ruff check --fix .
	ruff format .

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
