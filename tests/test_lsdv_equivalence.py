"""The within estimator must equal least-squares-dummy-variables (LSDV).

This is the defining property of the fixed-effects estimator, so we pin it
exactly rather than spot-checking individual coefficients.
"""

import numpy as np

from panelkit.estimators import FixedEffects


def _lsdv_slopes(df, exog, dummies):
    """Brute-force OLS of y on [X, intercept, dummy columns]."""
    y = df["y"].to_numpy(dtype=float)
    x = df[exog].to_numpy(dtype=float)
    design = np.column_stack([x, np.ones(len(df)), *dummies])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta[: len(exog)]


def _dummy_columns(codes):
    levels = np.unique(codes)[1:]  # drop one to avoid the dummy trap
    return [(codes == lvl).astype(float) for lvl in levels]


def test_within_equals_lsdv_one_way(fe_panel):
    fe = FixedEffects(fe_panel, "y", ["x1", "x2"], entity="firm", time="year").fit()
    entity_codes = fe_panel.sort_values(["firm", "year"])["firm"].to_numpy()
    df = fe_panel.sort_values(["firm", "year"]).reset_index(drop=True)
    lsdv = _lsdv_slopes(df, ["x1", "x2"], _dummy_columns(entity_codes))
    assert np.allclose(fe.params.to_numpy(), lsdv, atol=1e-8)


def test_within_equals_lsdv_unbalanced(unbalanced_panel):
    fe = FixedEffects(
        unbalanced_panel, "y", ["x1", "x2"], entity="firm", time="year"
    ).fit()
    df = unbalanced_panel.sort_values(["firm", "year"]).reset_index(drop=True)
    lsdv = _lsdv_slopes(df, ["x1", "x2"], _dummy_columns(df["firm"].to_numpy()))
    assert np.allclose(fe.params.to_numpy(), lsdv, atol=1e-8)


def test_within_equals_lsdv_two_way(fe_panel):
    fe = FixedEffects(
        fe_panel,
        "y",
        ["x1", "x2"],
        entity="firm",
        time="year",
        entity_effects=True,
        time_effects=True,
    ).fit()
    df = fe_panel.sort_values(["firm", "year"]).reset_index(drop=True)
    ent = df["firm"].to_numpy()
    tim = df["year"].to_numpy()
    dummies = _dummy_columns(ent) + _dummy_columns(tim)
    lsdv = _lsdv_slopes(df, ["x1", "x2"], dummies)
    assert np.allclose(fe.params.to_numpy(), lsdv, atol=1e-6)
