"""Small linear-algebra and array helpers shared across estimators."""

from __future__ import annotations

import numpy as np

from panelkit.exceptions import DimensionError, SingularMatrixError


def add_constant(x: np.ndarray, *, name_check: bool = True) -> np.ndarray:
    """Prepend a column of ones to a 2-D design matrix.

    Parameters
    ----------
    x:
        Design matrix of shape ``(n, k)``.
    name_check:
        If ``True``, refuse to add a constant when one already appears to be
        present (a column whose values are all equal), which would make the
        matrix singular.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise DimensionError(f"expected a 2-D array, got ndim={x.ndim}")
    if name_check and _has_constant_column(x):
        return x
    ones = np.ones((x.shape[0], 1))
    return np.hstack([ones, x])


def _has_constant_column(x: np.ndarray) -> bool:
    if x.shape[0] == 0:
        return False
    return bool(np.any(np.ptp(x, axis=0) == 0.0))


def lstsq_beta(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve the normal equations ``(X'X) b = X'y`` and return ``b``.

    Uses an explicit Cholesky-style solve via :func:`numpy.linalg.solve` and
    raises :class:`SingularMatrixError` on a rank-deficient design.
    """
    xtx = x.T @ x
    xty = x.T @ y
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - exercised in tests
        raise SingularMatrixError(
            "design matrix is singular; check for collinear regressors or "
            "a constant that is absorbed by the fixed effects"
        ) from exc


def inv_xtx(x: np.ndarray) -> np.ndarray:
    """Return ``(X'X)^-1`` with a clear error on singularity."""
    try:
        return np.linalg.inv(x.T @ x)
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError("(X'X) is not invertible") from exc


def matrix_rank(x: np.ndarray) -> int:
    """Numerical rank of ``x`` (thin wrapper around numpy for readability)."""
    return int(np.linalg.matrix_rank(x))
