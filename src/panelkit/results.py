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

    def __repr__(self) -> str:
        return (
            f"<PanelResults {self.estimator}: {len(self.params)} params, n={self.nobs}>"
        )
