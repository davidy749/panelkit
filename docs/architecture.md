# Architecture

`panelkit` is organised as a thin data layer, a set of pure transforms, a
covariance toolbox, and estimators that compose all three.

```text
        +-------------------+
        |   PanelData       |   normalise + integer-code (entity, time)
        +-------------------+
                 |
                 v
        +-------------------+        +-------------------+
        |   transforms      |        |   covariance      |
        |  within / between |        | classical/robust  |
        |  two-way / diff   |        | cluster / 2-way   |
        +-------------------+        +-------------------+
                 \                          /
                  \                        /
                   v                      v
            +--------------------------------+
            |        PanelEstimator          |   fit() owns cov dispatch
            |  Pooled / FE / FD / RE / Btwn  |
            +--------------------------------+
                            |
                            v
                   +-----------------+
                   |  PanelResults   |   params, cov, inference, summary()
                   +-----------------+
```

## Layers

**`data.py`** turns an arbitrary long DataFrame into a sorted view with integer
entity/time codes and cached cardinalities. Estimators never touch raw label
arrays; they ask for `entity_ids` / `time_ids`.

**`transforms.py`** holds the linear-algebra-free demeaning operations. They are
plain functions on numpy arrays so they can be unit-tested and reused (e.g. the
random-effects estimator calls the same `demean` the within estimator does).

**`covariance.py`** implements the sandwich estimators. Every function returns a
full covariance matrix and shares the `(X'X)^-1` *bread*; only the *meat*
differs. This keeps the finite-sample corrections in exactly one place.

**`estimators/`** subclasses implement `_estimate()` and hand back a `_Fit`. The
base class `PanelEstimator.fit()` maps `cov_type` onto the covariance functions,
so adding an estimator never means re-implementing standard errors.

**`results.py`** is presentation and inference only — it has no knowledge of how
the model was fit.

## Why this split

The covariance dispatch lives in the base class precisely so that the choice of
estimator and the choice of standard error are orthogonal. You can request
clustered SEs from pooled OLS, the within estimator, or first differences with
identical syntax.
