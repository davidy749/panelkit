"""Exception types raised by panelkit."""

from __future__ import annotations


class PanelKitError(Exception):
    """Base class for all panelkit errors."""


class PanelStructureError(PanelKitError):
    """Raised when the (entity, time) index is malformed or duplicated."""


class DimensionError(PanelKitError):
    """Raised when array shapes are incompatible."""


class SingularMatrixError(PanelKitError):
    """Raised when the design matrix is rank-deficient and cannot be inverted."""


class AbsorbError(PanelKitError):
    """Raised when a regressor is collinear with the absorbed fixed effects."""
