# Contributing

Thanks for your interest in panelkit! Bug reports, estimator requests, and pull
requests are all welcome.

## Development setup

```bash
git clone https://github.com/davidy749/panelkit
cd panelkit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before you open a PR

```bash
ruff check .
ruff format --check .
mypy
pytest --cov=panelkit
```

CI runs the same checks across Python 3.9–3.12, so it pays to run them locally.

## Guidelines

- **Correctness first.** New estimators or covariance types should come with a
  test that validates the numbers against a reference (Stata, R `plm`,
  `linearmodels`, or a closed-form case). State the reference in the PR.
- Keep modules small and pure where possible — transforms and covariance
  functions take arrays and return arrays.
- Public functions get type hints and a docstring.
- Add a `CHANGELOG.md` entry for anything user-facing.

## Commit messages

Conventional commits are encouraged (`feat:`, `fix:`, `docs:`, `test:`,
`refactor:`) but not enforced.
