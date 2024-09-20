import panelkit


def test_version_is_exposed():
    assert isinstance(panelkit.__version__, str)
    assert panelkit.__version__.count(".") >= 2
