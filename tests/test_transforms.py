import numpy as np

from panelkit.transforms import (
    demean,
    first_difference,
    group_means,
    two_way_demean,
)


def test_group_means():
    values = np.array([[1.0], [3.0], [10.0], [20.0]])
    groups = np.array([0, 0, 1, 1])
    means = group_means(values, groups)
    assert np.allclose(means.ravel(), [2.0, 2.0, 15.0, 15.0])


def test_demean_removes_group_mean():
    values = np.array([[1.0], [3.0], [10.0], [20.0]])
    groups = np.array([0, 0, 1, 1])
    out = demean(values, groups)
    # each group should now sum to zero
    assert abs(out[:2].sum()) < 1e-12
    assert abs(out[2:].sum()) < 1e-12


def test_two_way_demean_zero_row_and_col_means():
    rng = np.random.default_rng(1)
    entity = np.repeat(np.arange(5), 4)
    time = np.tile(np.arange(4), 5)
    values = rng.normal(size=(20, 1))
    out = two_way_demean(values, entity, time)
    for g in range(5):
        assert abs(out[entity == g].sum()) < 1e-6
    for tt in range(4):
        assert abs(out[time == tt].sum()) < 1e-6


def test_first_difference_drops_first_per_entity():
    entity = np.array([0, 0, 0, 1, 1])
    time = np.array([0, 1, 2, 0, 1])
    values = np.array([[1.0], [2.0], [4.0], [10.0], [13.0]])
    diff = first_difference(values, entity, time)
    # 3 obs for entity 0 -> 2 diffs; 2 for entity 1 -> 1 diff
    assert diff.shape == (3, 1)
    assert np.allclose(diff.ravel(), [1.0, 2.0, 3.0])
