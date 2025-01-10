import pytest

from panelkit.exceptions import PanelKitError
from panelkit.formula import parse_formula


def test_basic():
    dep, exog = parse_formula("lwage ~ exper + expersq + union")
    assert dep == "lwage"
    assert exog == ["exper", "expersq", "union"]


def test_strips_whitespace():
    dep, exog = parse_formula("  y~x1+x2 ")
    assert dep == "y"
    assert exog == ["x1", "x2"]


@pytest.mark.parametrize("bad", ["y + x", "~ x", "y ~", "y ~ x + x", "y ~ x + 1"])
def test_invalid(bad):
    with pytest.raises(PanelKitError):
        parse_formula(bad)
