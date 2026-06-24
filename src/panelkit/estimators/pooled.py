"""Pooled OLS: ignore the panel structure and run plain OLS with a constant."""

from __future__ import annotations

import numpy as np

from panelkit.estimators.base import _Fit, PanelEstimator
from panelkit.transforms import demean
from panelkit.utils import add_constant, lstsq_beta


class PooledOLS(PanelEstimator):
    """Ordinary least squares on the stacked panel.

    Adds an intercept and treats every observation as independent. Useful as a
    baseline and as the null model in a poolability (Chow) test.
    """

    name = "PooledOLS"

    def _estimate(self) -> _Fit:
        design = add_constant(self._x, name_check=False)
        names = ["const", *self.exog]
        beta = lstsq_beta(design, self._y)
        resid = self._y - design @ beta
        n, k = design.shape

        y_centered = self._y - self._y.mean()
        tss = float(y_centered @ y_centered)
        ssr = float(resid @ resid)
        rsquared = 1.0 - ssr / tss if tss > 0 else 0.0

        return _Fit(
            params=beta,
            param_names=names,
            design=design,
            resid=resid,
            df_resid=n - k,
            n_params=k,
            rsquared=rsquared,
            rsquared_within=self._within_r2(beta[1:]),
        )

    def _within_r2(self, slopes: np.ndarray) -> float:
        ent = self.panel.entity_ids
        yw = demean(self._y, ent).ravel()
        xw = demean(self._x, ent)
        resid = yw - xw @ slopes
        denom = float(yw @ yw)
        return 1.0 - float(resid @ resid) / denom if denom > 0 else 0.0
