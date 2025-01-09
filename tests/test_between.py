import numpy as np
import pytest

from panelkit.estimators import BetweenEstimator
from panelkit.exceptions import PanelKitError


def test_between_runs(fe_panel):
    res = BetweenEstimator(
        fe_panel, "y", ["x1", "x2"], entity="firm", time="year"
    ).fit()
    assert "const" in res.params.index
    # between estimator uses one row per entity
    assert res.nobs == 480
    assert res.df_resid == 60 - 3


def test_between_rejects_clustering(fe_panel):
    model = BetweenEstimator(fe_panel, "y", ["x1", "x2"], entity="firm", time="year")
    with pytest.raises(PanelKitError):
        model.fit(cov_type="clustered", cluster_entity=True)


def test_between_robust(fe_panel):
    res = BetweenEstimator(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit(
        cov_type="robust"
    )
    assert np.all(res.std_errors.to_numpy() > 0)
