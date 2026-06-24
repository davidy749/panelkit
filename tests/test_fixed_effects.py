import numpy as np
import pytest

from panelkit.estimators import FixedEffects
from panelkit.exceptions import AbsorbError
from tests.conftest import TRUE_SLOPES


def test_within_recovers_slopes(fe_panel):
    res = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    assert np.allclose(res.params.to_numpy(), TRUE_SLOPES, atol=0.15)
    assert list(res.params.index) == ["x1", "x2"]


def test_within_beats_pooled_bias(fe_panel):
    from panelkit.estimators import PooledOLS

    fe = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    pooled = PooledOLS(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    fe_err = np.abs(fe.params.to_numpy() - TRUE_SLOPES).sum()
    pooled_err = np.abs(pooled.params[["x1", "x2"]].to_numpy() - TRUE_SLOPES).sum()
    assert fe_err < pooled_err


def test_two_way_runs(fe_panel):
    res = FixedEffects(
        fe_panel,
        "y",
        ["x1", "x2"],
        entity="firm",
        time="year",
        entity_effects=True,
        time_effects=True,
    ).fit()
    assert res.df_resid > 0
    assert np.all(res.std_errors.to_numpy() > 0)


def test_time_invariant_regressor_raises(fe_panel):
    df = fe_panel.copy()
    df["const_by_firm"] = df["firm"].astype(float)  # invariant within firm
    with pytest.raises(AbsorbError):
        FixedEffects(df, "y", ["x1", "const_by_firm"], entity="firm", time="year").fit()


def test_clustered_se_differs_from_classical(fe_panel):
    model = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year")
    classical = model.fit(cov_type="unadjusted").std_errors
    clustered = model.fit(cov_type="clustered", cluster_entity=True).std_errors
    assert not np.allclose(classical.to_numpy(), clustered.to_numpy())


def test_formula_interface(fe_panel):
    res = FixedEffects(
        fe_panel, formula="y ~ x1 + x2", entity="firm", time="year"
    ).fit()
    assert list(res.params.index) == ["x1", "x2"]
