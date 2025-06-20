import numpy as np

from panelkit.estimators import PooledOLS


def test_pooled_has_constant(fe_panel):
    res = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    assert "const" in res.params.index
    assert res.params.shape[0] == 3


def test_pooled_rsquared_in_unit_interval(fe_panel):
    res = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    assert 0.0 <= res.rsquared <= 1.0


def test_robust_default(fe_panel):
    res = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit(
        cov_type="robust"
    )
    assert np.all(res.std_errors.to_numpy() > 0)


def test_hc3_via_estimator(fe_panel):
    model = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year")
    hc1 = model.fit(cov_type="robust").std_errors
    hc3 = model.fit(cov_type="HC3").std_errors
    # HC3 is the more conservative correction
    assert np.all(hc3.to_numpy() >= hc1.to_numpy())
