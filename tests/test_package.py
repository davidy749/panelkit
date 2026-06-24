import panelkit


def test_version_is_exposed():
    assert isinstance(panelkit.__version__, str)
    assert panelkit.__version__.count(".") >= 2


def test_public_api_surface():
    # the names we promise to keep stable
    expected = {
        "BetweenEstimator",
        "FirstDifference",
        "FixedEffects",
        "PanelData",
        "PanelResults",
        "PooledOLS",
        "RandomEffects",
        "hausman",
        "poolability_f_test",
        "simulate_panel",
    }
    assert expected <= set(panelkit.__all__)
    for name in expected:
        assert hasattr(panelkit, name)
