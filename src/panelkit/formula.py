"""A deliberately tiny formula parser.

panelkit does not depend on patsy/formulaic. It supports the common case of a
single dependent variable regressed on a sum of named columns::

    "lwage ~ exper + expersq + union"

Intercept handling is left to the estimator (fixed effects absorb it; pooled
OLS adds one explicitly), so ``+ 1`` / ``- 1`` terms are not accepted here.
"""

from __future__ import annotations

from panelkit.exceptions import PanelKitError


def parse_formula(formula: str) -> tuple[str, list[str]]:
    """Split ``"y ~ x1 + x2"`` into ``("y", ["x1", "x2"])``."""
    if "~" not in formula:
        raise PanelKitError("formula must contain a single '~'")
    lhs, rhs = formula.split("~", 1)
    dependent = lhs.strip()
    if not dependent:
        raise PanelKitError("formula has no dependent variable")

    terms = [t.strip() for t in rhs.split("+")]
    exog = [t for t in terms if t]
    if any(t in {"0", "1", "-1"} for t in exog):
        raise PanelKitError(
            "intercept terms ('0', '1', '-1') are not supported; "
            "intercept handling is controlled by the estimator"
        )
    if not exog:
        raise PanelKitError("formula has no regressors")
    if len(set(exog)) != len(exog):
        raise PanelKitError("duplicate regressor in formula")
    return dependent, exog
