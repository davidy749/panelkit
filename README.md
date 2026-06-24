# panelkit

[![CI](https://github.com/davidy749/panelkit/actions/workflows/ci.yml/badge.svg)](https://github.com/davidy749/panelkit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Panel data econometrics for Python — fixed effects, random effects, pooled and
between estimators, first differences, and a full set of robust and clustered
standard errors. Small, dependency-light (numpy / pandas / scipy), and built to
agree with Stata and R's `plm` on the textbook estimators.

## Why another panel library?

`panelkit` aims to be the smallest thing that still does panel econometrics
*correctly*: the within transform with the right degrees of freedom, Swamy-Arora
random effects, one- and two-way clustered standard errors with the standard
finite-sample corrections, and a Hausman test that lines up with what you'd get
from `xtreg`. No GPU, no formula DSL to learn, no heavy dependency tree.

## Install

```bash
pip install panelkit
```

From source:

```bash
git clone https://github.com/davidy749/panelkit
cd panelkit
pip install -e ".[dev]"
```

## Quick start

```python
import panelkit as pk

# a balanced panel; bring your own DataFrame in long format
df = pk.simulate_panel(n_entities=200, n_periods=10, correlate_effect=0.6, seed=1)

model = pk.FixedEffects(df, "y", ["x1", "x2"], entity="entity", time="time")
res = model.fit(cov_type="clustered", cluster_entity=True)
print(res.summary())
```

A formula interface is available too:

```python
pk.FixedEffects(df, formula="y ~ x1 + x2", entity="entity", time="time").fit()
```

## Estimators

| Class | Variation used | Notes |
| --- | --- | --- |
| `PooledOLS` | all | baseline OLS with an intercept |
| `BetweenEstimator` | cross-sectional | OLS on entity means |
| `FixedEffects` | within | entity, time, or two-way effects |
| `FirstDifference` | within (differenced) | robust to random-walk errors |
| `RandomEffects` | GLS | Swamy-Arora variance components |

## Standard errors

Pass `cov_type` to `.fit()`:

- `"unadjusted"` — classical homoskedastic
- `"robust"` / `"HC0"` — heteroskedasticity-robust (HC1 by default)
- `"clustered"` with `cluster_entity=True` and/or `cluster_time=True` — one- and
  two-way cluster-robust (Cameron-Gelbach-Miller)

## Specification tests

```python
fe = pk.FixedEffects(df, "y", ["x1", "x2"], entity="entity", time="time").fit()
re = pk.RandomEffects(df, "y", ["x1", "x2"], entity="entity", time="time").fit()
print(pk.hausman(fe, re))
```

## Validation

The within estimator is pinned against a brute-force least-squares-dummy-variable
regression (one-way, two-way, and unbalanced) in the test suite, and the
clustered/robust corrections follow the textbook finite-sample formulas, so the
numbers line up with Stata's `xtreg` and R's `plm`. See `tests/` for the exact
checks.

## Documentation

- [Usage guide](docs/usage.md)
- [Architecture](docs/architecture.md)
- [API reference](docs/api-reference.md)
- [Design notes](docs/design-notes.md)

## License

MIT © David Young
