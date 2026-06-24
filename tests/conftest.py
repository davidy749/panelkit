"""Shared fixtures: synthetic panels with known data-generating processes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

N_ENTITIES = 60
T = 8
TRUE_SLOPES = np.array([2.0, -1.0])
TRUE_CONST = 1.0


def _make_panel(*, correlate_effect: bool, seed: int) -> pd.DataFrame:
    """Balanced panel y = const + x1*2 - x2*1 + alpha_i + eps.

    When ``correlate_effect`` is True the regressors are correlated with the
    entity effect, so pooled OLS is biased and the within estimator is needed.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N_ENTITIES):
        alpha = rng.normal(scale=2.0)
        shift = alpha if correlate_effect else 0.0
        for t in range(T):
            x1 = rng.normal() + 0.5 * shift
            x2 = rng.normal() - 0.3 * shift
            eps = rng.normal(scale=1.0)
            y = TRUE_CONST + TRUE_SLOPES[0] * x1 + TRUE_SLOPES[1] * x2 + alpha + eps
            rows.append({"firm": i, "year": 2000 + t, "y": y, "x1": x1, "x2": x2})
    return pd.DataFrame(rows)


@pytest.fixture
def fe_panel() -> pd.DataFrame:
    """Regressors correlated with the entity effect (FE-appropriate)."""
    return _make_panel(correlate_effect=True, seed=12345)


@pytest.fixture
def re_panel() -> pd.DataFrame:
    """Regressors independent of the entity effect (RE-appropriate)."""
    return _make_panel(correlate_effect=False, seed=999)


@pytest.fixture
def unbalanced_panel(fe_panel: pd.DataFrame) -> pd.DataFrame:
    """Drop a handful of rows to break balance."""
    return fe_panel.drop(index=[3, 4, 5, 100, 101]).reset_index(drop=True)
