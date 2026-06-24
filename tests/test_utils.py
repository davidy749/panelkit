import numpy as np
import pytest

from panelkit.exceptions import DimensionError, SingularMatrixError
from panelkit.utils import add_constant, lstsq_beta, matrix_rank


def test_add_constant_prepends_ones():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = add_constant(x, name_check=False)
    assert out.shape == (2, 3)
    assert np.allclose(out[:, 0], 1.0)


def test_add_constant_skips_when_present():
    x = np.array([[1.0, 2.0], [1.0, 4.0]])  # first column already constant
    out = add_constant(x)
    assert out.shape == (2, 2)


def test_add_constant_rejects_1d():
    with pytest.raises(DimensionError):
        add_constant(np.array([1.0, 2.0]))


def test_lstsq_beta_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    beta = np.array([1.0, -2.0, 0.5])
    y = x @ beta + rng.normal(scale=1e-6, size=50)
    est = lstsq_beta(x, y)
    assert np.allclose(est, beta, atol=1e-4)


def test_lstsq_beta_singular():
    x = np.ones((10, 2))  # collinear
    y = np.arange(10.0)
    with pytest.raises(SingularMatrixError):
        lstsq_beta(x, y)


def test_matrix_rank():
    assert matrix_rank(np.eye(3)) == 3
