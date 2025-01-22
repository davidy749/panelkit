"""Specification tests that compare two fitted panel models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from panelkit.exceptions import PanelKitError
from panelkit.results import PanelResults


@dataclass(frozen=True)
class TestResult:
    """Outcome of a hypothesis test."""

    name: str
    statistic: float
    df: int
    pvalue: float

    def __str__(self) -> str:
        return (
            f"{self.name}: stat={self.statistic:.4f}, df={self.df}, "
            f"p-value={self.pvalue:.4g}"
        )


def hausman(fe: PanelResults, re: PanelResults) -> TestResult:
    """Hausman (1978) test of fixed vs random effects.

    Under the null the random-effects estimator is consistent and efficient;
    a large statistic favours fixed effects. The test is evaluated over the
    slope coefficients common to both models (the intercept is excluded).
    """
    shared = [name for name in fe.params.index if name in re.params.index]
    if not shared:
        raise PanelKitError("the two models share no common coefficients")

    b_fe = fe.params[shared].to_numpy()
    b_re = re.params[shared].to_numpy()
    v_fe = fe.cov.loc[shared, shared].to_numpy()
    v_re = re.cov.loc[shared, shared].to_numpy()

    diff = b_fe - b_re
    var_diff = v_fe - v_re
    stat = float(diff @ np.linalg.pinv(var_diff) @ diff)
    stat = abs(stat)  # guard against a tiny negative from a non-PSD difference
    df = len(shared)
    pvalue = float(stats.chi2.sf(stat, df))
    return TestResult(name="Hausman", statistic=stat, df=df, pvalue=pvalue)


def poolability_f_test(
    pooled: PanelResults, fe: PanelResults, n_entities: int
) -> TestResult:
    """F-test for the joint significance of entity fixed effects.

    Compares restricted (pooled OLS) and unrestricted (within) residual sums of
    squares. A rejection means the entity effects matter and pooled OLS is
    misspecified.
    """
    ssr_r = float(pooled.resid @ pooled.resid)
    ssr_u = float(fe.resid @ fe.resid)
    if ssr_u <= 0:
        raise PanelKitError("unrestricted SSR is non-positive")

    df1 = n_entities - 1
    df2 = fe.df_resid
    stat = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
    pvalue = float(stats.f.sf(stat, df1, df2))
    return TestResult(name="Poolability F", statistic=stat, df=df1, pvalue=pvalue)
