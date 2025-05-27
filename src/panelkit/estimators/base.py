"""Shared machinery for panel estimators.

Subclasses implement :meth:`_estimate`, returning the fitted coefficients and
the pieces needed to build standard errors. The base class owns the covariance
dispatch (classical / robust / one- and two-way clustered) and assembles the
final :class:`~panelkit.results.PanelResults`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from panelkit import covariance as cov_mod
from panelkit.data import PanelData
from panelkit.exceptions import PanelKitError
from panelkit.formula import parse_formula
from panelkit.results import PanelResults


@dataclass
class _Fit:
    """Intermediate output of :meth:`_estimate`."""

    params: np.ndarray
    param_names: list[str]
    # design matrix on which the score X*e is formed (already transformed)
    design: np.ndarray
    resid: np.ndarray
    df_resid: int
    n_params: int  # effective parameters for finite-sample corrections
    rsquared: float
    rsquared_within: float


class PanelEstimator(ABC):
    """Base class for all panel estimators.

    Parameters
    ----------
    data:
        Long-format panel.
    dependent:
        Name of the dependent variable column.
    exog:
        Regressor column names. Mutually exclusive with ``formula``.
    entity, time:
        Index column names.
    formula:
        A patsy-lite formula such as ``"y ~ x1 + x2"``. When given, ``dependent``
        and ``exog`` are derived from it.
    """

    name = "Panel"

    def __init__(
        self,
        data: pd.DataFrame,
        dependent: str | None = None,
        exog: list[str] | None = None,
        *,
        entity: str,
        time: str,
        formula: str | None = None,
    ) -> None:
        if formula is not None:
            dependent, exog = parse_formula(formula)
        if dependent is None or exog is None:
            raise PanelKitError("provide either (dependent, exog) or a formula")

        self.panel = PanelData(data, entity=entity, time=time)
        self.dependent = dependent
        self.exog = list(exog)
        self._y = self.panel.y(dependent)
        self._x = self.panel.X(self.exog)

    # -- public API ---------------------------------------------------------
    def fit(self, cov_type: str = "robust", **cov_kwds: object) -> PanelResults:
        """Estimate the model and return results with the chosen covariance."""
        fit = self._estimate()
        cov = self._covariance(fit, cov_type, cov_kwds)
        index = pd.Index(fit.param_names, name="variable")
        return PanelResults(
            estimator=self.name,
            params=pd.Series(fit.params, index=index),
            cov=pd.DataFrame(cov, index=index, columns=index),
            nobs=self.panel.dims.n_obs,
            df_resid=fit.df_resid,
            resid=fit.resid,
            rsquared=fit.rsquared,
            rsquared_within=fit.rsquared_within,
            cov_type=self._describe_cov(cov_type, cov_kwds),
        )

    # -- subclass hook ------------------------------------------------------
    @abstractmethod
    def _estimate(self) -> _Fit:
        """Compute coefficients and return a :class:`_Fit`."""

    # -- covariance dispatch ------------------------------------------------
    def _covariance(self, fit: _Fit, cov_type: str, cov_kwds: dict) -> np.ndarray:
        ct = cov_type.lower()
        if ct in {"unadjusted", "classical", "homoskedastic"}:
            return cov_mod.classical_cov(fit.design, fit.resid, fit.df_resid)
        if ct in {"robust", "hc0", "hc1", "hc2", "hc3"}:
            kind = "HC1" if ct == "robust" else ct.upper()
            return cov_mod.robust_cov(fit.design, fit.resid, fit.df_resid, kind=kind)
        if ct in {"clustered", "cluster"}:
            return self._clustered(fit, cov_kwds)
        raise PanelKitError(f"unknown cov_type {cov_type!r}")

    def _clustered(self, fit: _Fit, cov_kwds: dict) -> np.ndarray:
        by_entity = bool(cov_kwds.get("cluster_entity", False))
        by_time = bool(cov_kwds.get("cluster_time", False))
        if not (by_entity or by_time):
            by_entity = True  # the natural default for panels
        ent = self.panel.entity_ids
        tim = self.panel.time_ids
        if by_entity and by_time:
            return cov_mod.two_way_cluster_cov(
                fit.design,
                fit.resid,
                ent,
                tim,
                df_resid=fit.df_resid,
                n_params=fit.n_params,
            )
        clusters = ent if by_entity else tim
        return cov_mod.cluster_cov(
            fit.design,
            fit.resid,
            clusters,
            df_resid=fit.df_resid,
            n_params=fit.n_params,
        )

    @staticmethod
    def _describe_cov(cov_type: str, cov_kwds: dict) -> str:
        ct = cov_type.lower()
        if ct in {"clustered", "cluster"}:
            parts = []
            if cov_kwds.get("cluster_entity"):
                parts.append("entity")
            if cov_kwds.get("cluster_time"):
                parts.append("time")
            if not parts:
                parts = ["entity"]
            return f"clustered({'+'.join(parts)})"
        return cov_type.lower()
