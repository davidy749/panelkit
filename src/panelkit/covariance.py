"""Covariance estimators for panel regressions.

Every estimator returns the full ``(k, k)`` covariance matrix of the
coefficient vector. They share the *sandwich* form

    V = (X'X)^-1  ·  M  ·  (X'X)^-1

where the *bread* ``(X'X)^-1`` is common and only the *meat* ``M`` changes.
"""

from __future__ import annotations

import numpy as np

from panelkit.exceptions import DimensionError
from panelkit.utils import inv_xtx


def classical_cov(x: np.ndarray, resid: np.ndarray, df_resid: int) -> np.ndarray:
    """Homoskedastic OLS covariance ``s^2 (X'X)^-1``."""
    sigma2 = float(resid @ resid) / df_resid
    return sigma2 * inv_xtx(x)


def robust_cov(
    x: np.ndarray, resid: np.ndarray, df_resid: int, *, kind: str = "HC1"
) -> np.ndarray:
    """Heteroskedasticity-robust (White / Huber) covariance.

    ``kind`` selects the finite-sample adjustment:

    - ``HC0``: no adjustment.
    - ``HC1``: scale the meat by ``n / (n - k)`` (the default; matches Stata's
      ``, robust``).
    - ``HC2``: divide each squared residual by ``1 - h_ii``.
    - ``HC3``: divide each squared residual by ``(1 - h_ii) ** 2`` (the most
      conservative; good for small samples).

    ``h_ii`` are the leverages, the diagonal of the hat matrix
    ``X (X'X)^-1 X'``.
    """
    n, k = x.shape
    bread = inv_xtx(x)
    weights = resid**2
    kind_u = kind.upper()
    if kind_u in {"HC2", "HC3"}:
        leverage = np.einsum("ij,jk,ik->i", x, bread, x)
        denom = 1.0 - leverage
        weights = weights / (denom if kind_u == "HC2" else denom**2)
    elif kind_u not in {"HC0", "HC1"}:
        raise ValueError(f"unknown robust kind {kind!r}; use HC0/HC1/HC2/HC3")

    meat = (x * weights[:, None]).T @ x
    if kind_u == "HC1":
        meat *= n / (n - k)
    return bread @ meat @ bread


def cluster_cov(
    x: np.ndarray,
    resid: np.ndarray,
    clusters: np.ndarray,
    *,
    df_resid: int,
    n_params: int,
) -> np.ndarray:
    """One-way cluster-robust covariance (Liang-Zeger / Arellano).

    The meat sums the outer products of within-cluster score totals, with the
    standard finite-sample correction

        c = G/(G-1) · (N-1)/(N-K)

    where ``G`` is the number of clusters and ``K`` (``n_params``) the number
    of estimated coefficients.
    """
    if clusters.shape[0] != x.shape[0]:
        raise DimensionError("clusters must have one entry per observation")
    bread = inv_xtx(x)
    scores = x * resid[:, None]
    meat = _cluster_meat(scores, clusters)
    n = x.shape[0]
    n_clusters = int(np.unique(clusters).size)
    correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - n_params))
    return correction * (bread @ meat @ bread)


def two_way_cluster_cov(
    x: np.ndarray,
    resid: np.ndarray,
    cluster_a: np.ndarray,
    cluster_b: np.ndarray,
    *,
    df_resid: int,
    n_params: int,
) -> np.ndarray:
    """Two-way cluster-robust covariance (Cameron-Gelbach-Miller).

    ``V = V_a + V_b - V_{a∩b}`` where the intersection clusters are formed by
    the unique combinations of the two cluster variables.
    """
    intersection = _intersect_codes(cluster_a, cluster_b)
    v_a = cluster_cov(x, resid, cluster_a, df_resid=df_resid, n_params=n_params)
    v_b = cluster_cov(x, resid, cluster_b, df_resid=df_resid, n_params=n_params)
    v_ab = cluster_cov(x, resid, intersection, df_resid=df_resid, n_params=n_params)
    cov = v_a + v_b - v_ab
    return _make_psd(cov)


def _cluster_meat(scores: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    k = scores.shape[1]
    meat = np.zeros((k, k))
    for g in np.unique(clusters):
        sg = scores[clusters == g].sum(axis=0)
        meat += np.outer(sg, sg)
    return meat


def _intersect_codes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    pairs = np.stack([a, b], axis=1)
    _, codes = np.unique(pairs, axis=0, return_inverse=True)
    return codes.ravel()


def _make_psd(cov: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone by clipping eigenvalues.

    Two-way clustering can yield a non-PSD estimate in finite samples; clipping
    negative eigenvalues to zero is the conventional fix.
    """
    sym = (cov + cov.T) / 2.0
    vals, vecs = np.linalg.eigh(sym)
    vals = np.clip(vals, 0.0, None)
    return (vecs * vals) @ vecs.T
