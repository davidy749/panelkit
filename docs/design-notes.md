# Design notes

Scratchpad of the decisions and trade-offs behind the implementation.

## Degrees of freedom

For the within estimator the residual degrees of freedom are
`N - n_entities - K` (one-way) and `N - n_entities - n_periods + 1 - K`
(two-way). We subtract the absorbed effects explicitly rather than building the
dummy matrix, which would be wasteful for large `n_entities`.

## Clustered standard errors

The one-way cluster correction is

```text
c = G/(G-1) · (N-1)/(N-K)
```

with `K` the number of estimated parameters *including* the absorbed fixed
effects. This matches Stata's `xtreg, fe vce(cluster id)`. For two-way
clustering we use Cameron-Gelbach-Miller, `V = V_a + V_b - V_{a∩b}`, and project
the result onto the PSD cone by clipping negative eigenvalues — finite-sample
two-way estimates are not guaranteed to be positive semi-definite.

## Random effects

Variance components follow Swamy-Arora: `sigma^2_eps` from the within residuals,
`sigma^2_mu` from the between residuals. The quasi-demeaning factor is

```text
theta_i = 1 - sqrt( sigma^2_eps / (sigma^2_eps + T_i · sigma^2_mu) )
```

which is entity-specific, so unbalanced panels are handled without special
casing. `sigma^2_mu` is floored at zero.

## What is deliberately *not* here

- High-dimensional fixed effects / absorbing many factors (see `pyhdfe`).
- IV / GMM panel estimators (Arellano-Bond). Out of scope for v0.
- A formula DSL beyond `y ~ x1 + x2`; interactions and transforms belong to the
  caller or to patsy/formulaic.

## Open questions

- Driscoll-Kraay (spatial-correlation-robust) standard errors would be a natural
  next covariance type.
- The two-way within iteration could switch to the Somaini-Wolak closed form for
  the balanced case.
