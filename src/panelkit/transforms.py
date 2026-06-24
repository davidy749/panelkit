"""Group demeaning transforms used by the fixed/between/random estimators.

All functions operate on 2-D arrays of shape ``(n_obs, k)`` together with an
array of integer group codes. The within transform removes group means; the
between transform replaces each observation by its group mean.
"""

from __future__ import annotations

import numpy as np

from panelkit.exceptions import DimensionError


def group_means(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Return the per-row group mean of ``values``.

    The output has the same shape as ``values``; every row is replaced by the
    mean of its group.
    """
    values = _as2d(values)
    n_groups = int(groups.max()) + 1 if groups.size else 0
    counts = np.bincount(groups, minlength=n_groups).astype(float)
    counts[counts == 0.0] = np.nan
    sums = np.zeros((n_groups, values.shape[1]))
    np.add.at(sums, groups, values)
    means = sums / counts[:, None]
    return means[groups]


def demean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract group means (the within transform for a single dimension)."""
    values = _as2d(values)
    return values - group_means(values, groups)


def two_way_demean(
    values: np.ndarray,
    entity: np.ndarray,
    time: np.ndarray,
    *,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> np.ndarray:
    """Remove entity and time means jointly via alternating projections.

    For balanced panels a single pass of each demeaning would suffice, but the
    iterative scheme of Guimaraes & Portugal (2010) converges for unbalanced
    panels too, where the two effects are not orthogonal.
    """
    values = _as2d(values)
    out = values.copy()
    for _ in range(max_iter):
        prev = out
        out = demean(out, entity)
        out = demean(out, time)
        if np.max(np.abs(out - prev)) < tol:
            break
    return out


def first_difference(
    values: np.ndarray, entity: np.ndarray, time: np.ndarray
) -> np.ndarray:
    """Within-entity first differences, ordered by ``time``.

    Returns the differenced rows only; the first observation of each entity is
    dropped (it has no predecessor).
    """
    values = _as2d(values)
    order = np.lexsort((time, entity))
    sorted_vals = values[order]
    sorted_entity = entity[order]
    diff = np.diff(sorted_vals, axis=0)
    same_entity = sorted_entity[1:] == sorted_entity[:-1]
    return diff[same_entity]


def _as2d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise DimensionError(f"expected 1-D or 2-D array, got ndim={arr.ndim}")
    return arr
