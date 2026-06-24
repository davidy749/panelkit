"""Fixed-effects (within) estimator with optional two-way effects."""

from __future__ import annotations

import numpy as np

from panelkit.estimators.base import PanelEstimator, _Fit
from panelkit.exceptions import AbsorbError
from panelkit.transforms import demean, two_way_demean
from panelkit.utils import lstsq_beta


class FixedEffects(PanelEstimator):
    """The within estimator.

    Parameters
    ----------
    entity_effects:
        Absorb a dummy per entity (the classic LSDV / within estimator).
    time_effects:
        Absorb a dummy per time period as well (two-way fixed effects).

    Time-invariant regressors are collinear with entity effects and will raise
    :class:`~panelkit.exceptions.AbsorbError`.
    """

    name = "FixedEffects"

    def __init__(
        self,
        *args: object,
        entity_effects: bool = True,
        time_effects: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        if not (entity_effects or time_effects):
            raise AbsorbError(
                "at least one of entity_effects/time_effects must be True"
            )
        self.entity_effects = entity_effects
        self.time_effects = time_effects

    def _estimate(self) -> _Fit:
        ent = self.panel.entity_ids
        tim = self.panel.time_ids
        yw = self._transform(self._y.reshape(-1, 1), ent, tim).ravel()
        xw = self._transform(self._x, ent, tim)
        self._check_absorbed(xw)

        beta = lstsq_beta(xw, yw)
        resid = yw - xw @ beta
        ssr = float(resid @ resid)

        n = self.panel.dims.n_obs
        k = xw.shape[1]
        n_absorbed = self._absorbed_count()
        df_resid = n - n_absorbed - k

        within_denom = float(yw @ yw)
        y_centered = self._y - self._y.mean()
        total_denom = float(y_centered @ y_centered)

        return _Fit(
            params=beta,
            param_names=list(self.exog),
            design=xw,
            resid=resid,
            df_resid=df_resid,
            n_params=k + n_absorbed,
            rsquared=1.0 - ssr / total_denom if total_denom > 0 else 0.0,
            rsquared_within=1.0 - ssr / within_denom if within_denom > 0 else 0.0,
        )

    # -- helpers ------------------------------------------------------------
    def _transform(
        self, values: np.ndarray, ent: np.ndarray, tim: np.ndarray
    ) -> np.ndarray:
        if self.entity_effects and self.time_effects:
            return two_way_demean(values, ent, tim)
        if self.entity_effects:
            return demean(values, ent)
        return demean(values, tim)

    def _absorbed_count(self) -> int:
        d = self.panel.dims
        if self.entity_effects and self.time_effects:
            return d.n_entities + d.n_periods - 1
        if self.entity_effects:
            return d.n_entities
        return d.n_periods

    def _check_absorbed(self, xw: np.ndarray) -> None:
        scale = np.maximum(np.abs(self._x).max(axis=0), 1.0)
        dead = np.where(np.abs(xw).max(axis=0) <= 1e-9 * scale)[0]
        if dead.size:
            names = ", ".join(self.exog[i] for i in dead)
            raise AbsorbError(
                f"regressor(s) [{names}] are collinear with the absorbed "
                "fixed effects (e.g. time-invariant under entity effects)"
            )
