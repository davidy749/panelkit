"""Random-effects estimator using Swamy-Arora variance components."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from panelkit.estimators.base import PanelEstimator, _Fit
from panelkit.transforms import demean, group_means, within_r_squared
from panelkit.utils import add_constant, lstsq_beta


@dataclass(frozen=True)
class VarianceComponents:
    """Estimated idiosyncratic and entity-effect variances."""

    sigma2_epsilon: float
    sigma2_mu: float

    @property
    def rho(self) -> float:
        """Share of variance due to the entity effect."""
        total = self.sigma2_epsilon + self.sigma2_mu
        return self.sigma2_mu / total if total > 0 else 0.0


class RandomEffects(PanelEstimator):
    """Feasible GLS random-effects estimator.

    The entity effect is treated as a random draw uncorrelated with the
    regressors. Variance components follow Swamy & Arora (1972): the
    idiosyncratic variance comes from the within residuals and the entity
    variance from the between residuals. Estimation is then OLS on the
    quasi-demeaned data ``y_it - theta_i * ybar_i``.
    """

    name = "RandomEffects"

    def _estimate(self) -> _Fit:
        ent = self.panel.entity_ids
        vc = self._variance_components()
        theta = self._theta(ent, vc)

        ybar = group_means(self._y.reshape(-1, 1), ent).ravel()
        xbar = group_means(self._x, ent)
        y_star = self._y - theta * ybar
        x_star = self._x - theta[:, None] * xbar
        const_star = 1.0 - theta
        design = np.column_stack([const_star, x_star])
        names = ["const", *self.exog]

        beta = lstsq_beta(design, y_star)
        resid = y_star - design @ beta
        n, k = design.shape

        centered = self._y - self._y.mean()
        tss = float(centered @ centered)
        resid_levels = self._y - self._fitted_levels(beta)
        ssr_levels = float(resid_levels @ resid_levels)

        return _Fit(
            params=beta,
            param_names=names,
            design=design,
            resid=resid,
            df_resid=n - k,
            n_params=k,
            rsquared=1.0 - ssr_levels / tss if tss > 0 else 0.0,
            rsquared_within=within_r_squared(
                self._y, self._x, beta[1:], self.panel.entity_ids
            ),
        )

    # -- variance components ------------------------------------------------
    def _variance_components(self) -> VarianceComponents:
        ent = self.panel.entity_ids
        k = self._x.shape[1]
        n = self.panel.dims.n_obs
        n_entities = self.panel.dims.n_entities

        # idiosyncratic variance from the within (FE) residuals
        yw = demean(self._y.reshape(-1, 1), ent).ravel()
        xw = demean(self._x, ent)
        beta_w = lstsq_beta(xw, yw)
        resid_w = yw - xw @ beta_w
        sigma2_eps = float(resid_w @ resid_w) / (n - n_entities - k)

        # between residual variance
        _, first = np.unique(ent, return_index=True)
        ybar = group_means(self._y.reshape(-1, 1), ent).ravel()[first]
        xbar = group_means(self._x, ent)[first]
        design_b = add_constant(xbar, name_check=False)
        beta_b = lstsq_beta(design_b, ybar)
        resid_b = ybar - design_b @ beta_b
        sigma2_between = float(resid_b @ resid_b) / (n_entities - k - 1)

        # TODO: for unbalanced panels the exact Swamy-Arora correction uses the
        # trace term tr[(Z'Z)^-1 ...] rather than the mean group size; the
        # difference is small for nearly-balanced panels but worth revisiting.
        t_bar = n / n_entities
        sigma2_mu = max(sigma2_between - sigma2_eps / t_bar, 0.0)
        return VarianceComponents(sigma2_epsilon=sigma2_eps, sigma2_mu=sigma2_mu)

    def _theta(self, ent: np.ndarray, vc: VarianceComponents) -> np.ndarray:
        counts = self.panel.counts_per_entity().astype(float)
        denom = vc.sigma2_epsilon + counts * vc.sigma2_mu
        theta_by_entity = 1.0 - np.sqrt(vc.sigma2_epsilon / denom)
        return theta_by_entity[ent]

    def variance_components(self) -> VarianceComponents:
        """Public accessor for the estimated variance components."""
        return self._variance_components()

    # -- fit statistics -----------------------------------------------------
    def _fitted_levels(self, beta: np.ndarray) -> np.ndarray:
        return beta[0] + self._x @ beta[1:]
