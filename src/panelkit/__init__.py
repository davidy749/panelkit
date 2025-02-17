"""panelkit: panel data econometrics for Python.

Public API
----------
- :class:`PanelData` -- normalised long-format panel container.
- :class:`PooledOLS`, :class:`BetweenEstimator`, :class:`FixedEffects`,
  :class:`RandomEffects` -- estimators.
- :class:`PanelResults` -- estimation output with inference and ``summary()``.

Example
-------
>>> import panelkit as pk
>>> model = pk.FixedEffects(df, "y", ["x1", "x2"], entity="firm", time="year")
>>> res = model.fit(cov_type="clustered", cluster_entity=True)
>>> print(res.summary())
"""

from panelkit._version import __version__
from panelkit.data import PanelData
from panelkit.datasets import simulate_panel
from panelkit.diagnostics import hausman, poolability_f_test
from panelkit.estimators import (
    BetweenEstimator,
    FirstDifference,
    FixedEffects,
    PooledOLS,
    RandomEffects,
)
from panelkit.results import PanelResults

__all__ = [
    "BetweenEstimator",
    "FirstDifference",
    "FixedEffects",
    "PanelData",
    "PanelResults",
    "PooledOLS",
    "RandomEffects",
    "__version__",
    "hausman",
    "poolability_f_test",
    "simulate_panel",
]
