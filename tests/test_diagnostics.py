from panelkit.diagnostics import hausman, poolability_f_test
from panelkit.estimators import FixedEffects, PooledOLS, RandomEffects


def test_hausman_favours_fe_under_correlation(fe_panel):
    fe = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    re = RandomEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    result = hausman(fe, re)
    assert result.df == 2
    assert result.statistic > 0
    # regressors correlated with the effect -> RE inconsistent -> reject
    assert result.pvalue < 0.05


def test_hausman_not_rejected_under_independence(re_panel):
    fe = FixedEffects(re_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    re = RandomEffects(re_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    result = hausman(fe, re)
    assert result.pvalue > 0.01


def test_poolability_rejects_when_effects_present(fe_panel):
    pooled = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    fe = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    result = poolability_f_test(pooled, fe, n_entities=60)
    assert result.statistic > 0
    assert result.pvalue < 0.05


def test_test_result_str(fe_panel):
    pooled = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    fe = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    text = str(poolability_f_test(pooled, fe, n_entities=60))
    assert "Poolability F" in text
