"""Between estimator: OLS on entity means (the cross-sectional dimension)."""

from __future__ import annotations

import numpy as np

from panelkit.estimators.base import PanelEstimator, _Fit
from panelkit.exceptions import PanelKitError
from panelkit.transforms import group_means
from panelkit.utils import add_constant, lstsq_beta


class BetweenEstimator(PanelEstimator):
    """Regress entity-level means on each other.

    Uses only between-entity variation; complements the within estimator and
    feeds the variance-component estimates of :class:`RandomEffects`.
    """

    name = "BetweenEstimator"

    def _estimate(self) -> _Fit:
        ent = self.panel.entity_ids
        # collapse to one row per entity by taking the unique group means
        ybar_full = group_means(self._y.reshape(-1, 1), ent).ravel()
        xbar_full = group_means(self._x, ent)
        _, first = np.unique(ent, return_index=True)
        ybar = ybar_full[first]
        xbar = xbar_full[first]

        design = add_constant(xbar, name_check=False)
        names = ["const", *self.exog]
        beta = lstsq_beta(design, ybar)
        resid = ybar - design @ beta
        m, k = design.shape

        centered = ybar - ybar.mean()
        tss = float(centered @ centered)
        ssr = float(resid @ resid)
        r2 = 1.0 - ssr / tss if tss > 0 else 0.0

        return _Fit(
            params=beta,
            param_names=names,
            design=design,
            resid=resid,
            df_resid=m - k,
            n_params=k,
            rsquared=r2,
            rsquared_within=r2,
        )

    def _clustered(self, fit: _Fit, cov_kwds: dict) -> np.ndarray:
        raise PanelKitError(
            "clustered covariance is not defined for the between estimator; "
            "use cov_type='robust' or 'unadjusted'"
        )
