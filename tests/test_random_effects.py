import numpy as np

from panelkit.estimators import RandomEffects
from tests.conftest import TRUE_SLOPES


def test_random_effects_recovers_slopes(re_panel):
    res = RandomEffects(re_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    slopes = res.params[["x1", "x2"]].to_numpy()
    assert np.allclose(slopes, TRUE_SLOPES, atol=0.2)


def test_variance_components_nonnegative(re_panel):
    model = RandomEffects(re_panel, "y", ["x1", "x2"], entity="firm", time="year")
    vc = model.variance_components()
    assert vc.sigma2_epsilon > 0
    assert vc.sigma2_mu >= 0
    assert 0.0 <= vc.rho <= 1.0


def test_random_effects_reports_constant(re_panel):
    res = RandomEffects(re_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    assert "const" in res.params.index
    assert np.all(res.std_errors.to_numpy() > 0)
