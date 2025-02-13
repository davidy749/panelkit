"""First-difference estimator.

Differencing within each entity removes the entity effect, just like the within
transform. It is the more efficient choice when the idiosyncratic errors follow
a random walk, and is a useful robustness check against the within estimator.
"""

from __future__ import annotations

import numpy as np

from panelkit.estimators.base import PanelEstimator, _Fit
from panelkit.exceptions import AbsorbError
from panelkit.utils import lstsq_beta


class FirstDifference(PanelEstimator):
    """Regress ``Δy`` on ``Δx`` (no intercept, entity effects differenced out)."""

    name = "FirstDifference"

    def _estimate(self) -> _Fit:
        ent = self.panel.entity_ids
        tim = self.panel.time_ids
        order = np.lexsort((tim, ent))
        ent_sorted = ent[order]

        stacked = np.column_stack([self._y[order], self._x[order]])
        diff = np.diff(stacked, axis=0)
        keep = ent_sorted[1:] == ent_sorted[:-1]
        diff = diff[keep]
        self._fd_entity = ent_sorted[1:][keep]

        yd = diff[:, 0]
        xd = diff[:, 1:]
        if xd.shape[1] and np.all(np.abs(xd).max(axis=0) <= 1e-12):
            raise AbsorbError(
                "all regressors are time-invariant; nothing to difference"
            )

        beta = lstsq_beta(xd, yd)
        resid = yd - xd @ beta
        n, k = xd.shape

        centered = yd - yd.mean()
        tss = float(centered @ centered)
        ssr = float(resid @ resid)
        r2 = 1.0 - ssr / tss if tss > 0 else 0.0

        return _Fit(
            params=beta,
            param_names=list(self.exog),
            design=xd,
            resid=resid,
            df_resid=n - k,
            n_params=k,
            rsquared=r2,
            rsquared_within=r2,
        )

    def _clustered(self, fit: _Fit, cov_kwds: dict) -> np.ndarray:
        # differenced rows have their own entity alignment; only entity
        # clustering is well defined here.
        from panelkit import covariance as cov_mod

        if cov_kwds.get("cluster_time"):
            raise AbsorbError("time clustering is not supported for first differences")
        return cov_mod.cluster_cov(
            fit.design,
            fit.resid,
            self._fd_entity,
            df_resid=fit.df_resid,
            n_params=fit.n_params,
        )
