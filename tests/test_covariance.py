import numpy as np
import pytest

from panelkit.covariance import (
    classical_cov,
    cluster_cov,
    robust_cov,
    two_way_cluster_cov,
)


@pytest.fixture
def ols_setup():
    rng = np.random.default_rng(7)
    n, k = 200, 3
    x = np.column_stack([np.ones(n), rng.normal(size=(n, k - 1))])
    beta = np.array([1.0, 2.0, -1.0])
    resid = rng.normal(size=n)
    y = x @ beta + resid
    fitted_beta = np.linalg.solve(x.T @ x, x.T @ y)
    resid = y - x @ fitted_beta
    return x, resid


def test_classical_is_symmetric_psd(ols_setup):
    x, resid = ols_setup
    cov = classical_cov(x, resid, df_resid=x.shape[0] - x.shape[1])
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_hc1_larger_than_hc0_meat(ols_setup):
    x, resid = ols_setup
    hc0 = robust_cov(x, resid, df_resid=197, kind="HC0")
    hc1 = robust_cov(x, resid, df_resid=197, kind="HC1")
    # HC1 inflates by n/(n-k) > 1
    assert np.trace(hc1) > np.trace(hc0)


def test_cluster_cov_shape_and_symmetry(ols_setup):
    x, resid = ols_setup
    clusters = np.repeat(np.arange(20), 10)
    cov = cluster_cov(x, resid, clusters, df_resid=197, n_params=3)
    assert cov.shape == (3, 3)
    assert np.allclose(cov, cov.T)


def test_two_way_cluster_is_psd(ols_setup):
    x, resid = ols_setup
    a = np.repeat(np.arange(20), 10)
    b = np.tile(np.arange(10), 20)
    cov = two_way_cluster_cov(x, resid, a, b, df_resid=197, n_params=3)
    assert np.all(np.linalg.eigvalsh(cov) >= -1e-10)


def test_hc3_largest(ols_setup):
    x, resid = ols_setup
    traces = {
        kind: np.trace(robust_cov(x, resid, df_resid=197, kind=kind))
        for kind in ("HC0", "HC2", "HC3")
    }
    # HC3 inflates more than HC2, which inflates more than HC0
    assert traces["HC3"] > traces["HC2"] > traces["HC0"]


def test_unknown_robust_kind(ols_setup):
    x, resid = ols_setup
    with pytest.raises(ValueError):
        robust_cov(x, resid, df_resid=197, kind="HC9")
