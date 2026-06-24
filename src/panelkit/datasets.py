"""Deterministic panel simulators for examples, tests, and benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_panel(
    n_entities: int = 100,
    n_periods: int = 10,
    *,
    beta: tuple[float, ...] = (1.0, -0.5),
    const: float = 2.0,
    effect_sd: float = 1.0,
    noise_sd: float = 1.0,
    correlate_effect: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate a balanced panel from a linear fixed-effects DGP.

    Parameters
    ----------
    correlate_effect:
        Strength of the correlation between the regressors and the entity
        effect. ``0`` makes random effects consistent; a positive value biases
        pooled OLS and motivates the within estimator.

    Returns a long-format frame with columns ``entity``, ``time``, ``y`` and
    ``x1 ... xK`` where ``K = len(beta)``.
    """
    rng = np.random.default_rng(seed)
    k = len(beta)
    beta_arr = np.asarray(beta, dtype=float)
    records = []
    for i in range(n_entities):
        alpha = rng.normal(scale=effect_sd)
        for t in range(n_periods):
            x = rng.normal(size=k) + correlate_effect * alpha
            y = const + x @ beta_arr + alpha + rng.normal(scale=noise_sd)
            row = {"entity": i, "time": t, "y": float(y)}
            for j in range(k):
                row[f"x{j + 1}"] = float(x[j])
            records.append(row)
    return pd.DataFrame.from_records(records)


def regressor_names(k: int) -> list[str]:
    """Convenience: the regressor column names produced by :func:`simulate_panel`."""
    return [f"x{j + 1}" for j in range(k)]
