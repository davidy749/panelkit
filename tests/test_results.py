import numpy as np

from panelkit.estimators import FixedEffects


def _fit(fe_panel):
    return FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit(
        cov_type="clustered", cluster_entity=True
    )


def test_summary_contains_estimator_name(fe_panel):
    res = _fit(fe_panel)
    text = res.summary()
    assert "FixedEffects" in text
    assert "clustered(entity)" in text


def test_pvalues_in_unit_interval(fe_panel):
    res = _fit(fe_panel)
    assert np.all(res.pvalues.to_numpy() >= 0)
    assert np.all(res.pvalues.to_numpy() <= 1)


def test_conf_int_orders_low_high(fe_panel):
    res = _fit(fe_panel)
    ci = res.conf_int()
    assert np.all(ci["lower"].to_numpy() < ci["upper"].to_numpy())


def test_summary_frame_columns(fe_panel):
    res = _fit(fe_panel)
    frame = res.summary_frame()
    assert "coef" in frame.columns
    assert "std_err" in frame.columns
