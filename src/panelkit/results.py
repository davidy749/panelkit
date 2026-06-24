"""Result container shared by every estimator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PanelResults:
    """Estimation output: coefficients, covariance, and fit statistics.

    Parameters are stored as named :class:`pandas.Series` so that downstream
    code can address coefficients by name rather than position.
    """

    estimator: str
    params: pd.Series
    cov: pd.DataFrame
    nobs: int
    df_resid: int
    resid: np.ndarray
    rsquared: float
    rsquared_within: float
    cov_type: str
    extra: dict = field(default_factory=dict)

    # -- derived quantities -------------------------------------------------
    @property
    def std_errors(self) -> pd.Series:
        return pd.Series(np.sqrt(np.diag(self.cov.to_numpy())), index=self.params.index)

    @property
    def tstats(self) -> pd.Series:
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        t = np.abs(self.tstats.to_numpy())
        p = 2.0 * stats.t.sf(t, df=self.df_resid)
        return pd.Series(p, index=self.params.index)

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        crit = stats.t.ppf(1.0 - alpha / 2.0, df=self.df_resid)
        lo = self.params - crit * self.std_errors
        hi = self.params + crit * self.std_errors
        return pd.DataFrame({"lower": lo, "upper": hi})

    # statsmodels-style aliases for ergonomics
    @property
    def bse(self) -> pd.Series:
        return self.std_errors

    @property
    def tvalues(self) -> pd.Series:
        return self.tstats

    def wald_test(self, restrictions: dict[str, float]) -> tuple[float, int, float]:
        """Joint Wald test that the named coefficients equal the given values.

        ``restrictions={"x1": 0.0, "x2": 0.0}`` tests ``x1 = x2 = 0`` jointly.
        Returns ``(statistic, df, pvalue)`` from a chi-squared distribution.
        """
        names = list(restrictions)
        missing = [n for n in names if n not in self.params.index]
        if missing:
            raise KeyError(f"unknown coefficient(s): {missing}")
        diff = np.array([self.params[n] - restrictions[n] for n in names])
        sub_cov = self.cov.loc[names, names].to_numpy()
        stat = float(diff @ np.linalg.solve(sub_cov, diff))
        df = len(names)
        pvalue = float(stats.chi2.sf(stat, df))
        return stat, df, pvalue

    # -- presentation -------------------------------------------------------
    def summary_frame(self) -> pd.DataFrame:
        ci = self.conf_int()
        return pd.DataFrame(
            {
                "coef": self.params,
                "std_err": self.std_errors,
                "t": self.tstats,
                "P>|t|": self.pvalues,
                "[0.025": ci["lower"],
                "0.975]": ci["upper"],
            }
        )

    def summary(self) -> str:
        lines = [
            f"{self.estimator} estimation results",
            "=" * 64,
            f"  observations: {self.nobs:>10}    df resid: {self.df_resid:>10}",
            f"  R-squared:    {self.rsquared:>10.4f}    within R2: "
            f"{self.rsquared_within:>9.4f}",
            f"  cov type:     {self.cov_type}",
            "-" * 64,
        ]
        frame = self.summary_frame()
        with pd.option_context("display.float_format", lambda v: f"{v: .4f}"):
            lines.append(frame.to_string())
        lines.append("=" * 64)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"<PanelResults {self.estimator}: {len(self.params)} params, n={self.nobs}>"
        )
