import numpy as np
import pytest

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


def test_aliases_match(fe_panel):
    res = _fit(fe_panel)
    assert np.allclose(res.bse.to_numpy(), res.std_errors.to_numpy())
    assert np.allclose(res.tvalues.to_numpy(), res.tstats.to_numpy())


def test_wald_test_rejects_zero_slopes(fe_panel):
    res = _fit(fe_panel)
    stat, df, pvalue = res.wald_test({"x1": 0.0, "x2": 0.0})
    assert df == 2
    assert stat > 0
    assert pvalue < 0.05


def test_wald_test_unknown_coef(fe_panel):
    res = _fit(fe_panel)
    with pytest.raises(KeyError):
        res.wald_test({"nope": 0.0})


def test_str_is_summary(fe_panel):
    res = _fit(fe_panel)
    assert str(res) == res.summary()
    assert "FixedEffects" in repr(res)
