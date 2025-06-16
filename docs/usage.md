# Usage guide

## Data layout

`panelkit` works with **long-format** data: one row per (entity, time)
observation, with the entity and time identifiers as ordinary columns.

```text
entity  time   y      x1      x2
   0     2000  3.1    0.4    -1.2
   0     2001  2.7    0.1     0.3
   1     2000  5.5   -0.8     0.9
   ...
```

The pair `(entity, time)` must uniquely identify each row. `PanelData` sorts and
integer-codes the indices for you; duplicates raise `PanelStructureError`.

## Choosing an estimator

```python
import panelkit as pk

common = dict(entity="entity", time="time")
fe  = pk.FixedEffects(df, "y", ["x1", "x2"], **common).fit()
re  = pk.RandomEffects(df, "y", ["x1", "x2"], **common).fit()
fd  = pk.FirstDifference(df, "y", ["x1", "x2"], **common).fit()
```

Rules of thumb:

- If the entity effect is plausibly correlated with the regressors, use
  `FixedEffects` (or `FirstDifference`).
- If it is not, `RandomEffects` is more efficient — confirm with a Hausman test.
- `FixedEffects` cannot identify time-invariant regressors; they raise
  `AbsorbError`.

## Two-way fixed effects

```python
pk.FixedEffects(
    df, "y", ["x1", "x2"], entity="entity", time="time",
    entity_effects=True, time_effects=True,
).fit()
```

Two-way demeaning uses alternating projections, so it works on unbalanced
panels as well as balanced ones.

## Standard errors

```python
model = pk.FixedEffects(df, "y", ["x1"], entity="entity", time="time")
model.fit(cov_type="unadjusted")                         # classical
model.fit(cov_type="robust")                             # HC1
model.fit(cov_type="HC3")                                # HC2 / HC3 also available
model.fit(cov_type="clustered", cluster_entity=True)     # one-way
model.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)  # two-way
```

## Inference helpers

Every result exposes `params`, `std_errors`/`bse`, `tstats`/`tvalues`,
`pvalues`, `conf_int()`, and `summary()`. For joint hypotheses:

```python
stat, df, pval = res.wald_test({"x1": 0.0, "x2": 0.0})
```
