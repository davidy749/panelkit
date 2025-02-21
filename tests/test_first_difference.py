import numpy as np

from panelkit.estimators import FirstDifference
from tests.conftest import TRUE_SLOPES


def test_first_difference_recovers_slopes(fe_panel):
    res = FirstDifference(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    assert np.allclose(res.params.to_numpy(), TRUE_SLOPES, atol=0.2)
    assert list(res.params.index) == ["x1", "x2"]


def test_first_difference_no_constant(fe_panel):
    res = FirstDifference(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    assert "const" not in res.params.index


def test_first_difference_clustered(fe_panel):
    model = FirstDifference(fe_panel, "y", ["x1", "x2"], entity="firm", time="year")
    res = model.fit(cov_type="clustered", cluster_entity=True)
    assert np.all(res.std_errors.to_numpy() > 0)


def test_first_difference_unbalanced(unbalanced_panel):
    res = FirstDifference(
        unbalanced_panel, "y", ["x1", "x2"], entity="firm", time="year"
    ).fit()
    assert res.nobs == len(unbalanced_panel)
    assert np.all(np.isfinite(res.params.to_numpy()))
