# API reference

## Estimators

All estimators share the constructor signature

```python
Estimator(data, dependent=None, exog=None, *, entity, time, formula=None)
```

and the method

```python
.fit(cov_type="robust", **cov_kwds) -> PanelResults
```

| `cov_type` | meaning | extra kwargs |
| --- | --- | --- |
| `"unadjusted"` | classical homoskedastic | — |
| `"robust"` / `"HC0"` | White / Huber | — |
| `"clustered"` | cluster-robust | `cluster_entity`, `cluster_time` (bools) |

### `PooledOLS`
OLS on the stacked panel with an intercept.

### `BetweenEstimator`
OLS on entity means. Clustered covariance is undefined and raises.

### `FixedEffects(..., entity_effects=True, time_effects=False)`
Within estimator. Time-invariant regressors raise `AbsorbError`.

### `FirstDifference`
Regression in first differences (no intercept). Only entity clustering.

### `RandomEffects`
Swamy-Arora FGLS. Extra method `variance_components() -> VarianceComponents`
with fields `sigma2_epsilon`, `sigma2_mu`, and `rho`.

## `PanelResults`

| Attribute / method | Returns |
| --- | --- |
| `params` | coefficients (`pd.Series`) |
| `std_errors` / `bse` | standard errors |
| `tstats` / `tvalues` | t statistics |
| `pvalues` | two-sided p-values |
| `conf_int(alpha=0.05)` | confidence intervals |
| `rsquared`, `rsquared_within` | fit statistics |
| `wald_test(restrictions)` | `(stat, df, pvalue)` |
| `summary()` | formatted text table |

## Diagnostics

```python
panelkit.hausman(fe_result, re_result) -> TestResult
panelkit.poolability_f_test(pooled_result, fe_result, n_entities) -> TestResult
```

`TestResult` has `name`, `statistic`, `df`, and `pvalue`.

## Data

```python
panelkit.simulate_panel(n_entities=100, n_periods=10, *, beta=(1.0, -0.5),
                        const=2.0, effect_sd=1.0, noise_sd=1.0,
                        correlate_effect=0.0, seed=0) -> pd.DataFrame
```
