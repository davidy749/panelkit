import numpy as np

from panelkit.datasets import regressor_names, simulate_panel
from panelkit.estimators import FixedEffects


def test_simulate_shape():
    df = simulate_panel(n_entities=20, n_periods=5, beta=(1.0, -0.5), seed=1)
    assert len(df) == 100
    assert set(df.columns) == {"entity", "time", "y", "x1", "x2"}


def test_simulate_is_deterministic():
    a = simulate_panel(seed=42)
    b = simulate_panel(seed=42)
    assert a.equals(b)


def test_simulate_recovers_beta_with_within():
    df = simulate_panel(
        n_entities=120,
        n_periods=10,
        beta=(1.5, -0.7),
        correlate_effect=0.8,
        seed=7,
    )
    res = FixedEffects(df, "y", regressor_names(2), entity="entity", time="time").fit()
    assert np.allclose(res.params.to_numpy(), [1.5, -0.7], atol=0.1)
