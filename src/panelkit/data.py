"""The :class:`PanelData` container.

A panel data set is a collection of observations indexed by an *entity* (firm,
country, individual) and a *time* period. ``PanelData`` normalises a wide
variety of inputs into a sorted, integer-coded representation that the
estimators can consume cheaply.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from panelkit.exceptions import PanelStructureError


@dataclass(frozen=True)
class PanelDims:
    """Cardinalities of a panel."""

    n_obs: int
    n_entities: int
    n_periods: int
    balanced: bool


class PanelData:
    """Normalised view over a long-format panel.

    Parameters
    ----------
    frame:
        A long-format :class:`pandas.DataFrame`.
    entity:
        Column name identifying the entity (cross-sectional unit).
    time:
        Column name identifying the time period.

    The (entity, time) pair must uniquely identify each row.
    """

    def __init__(self, frame: pd.DataFrame, entity: str, time: str) -> None:
        if entity not in frame.columns:
            raise PanelStructureError(f"entity column {entity!r} not found")
        if time not in frame.columns:
            raise PanelStructureError(f"time column {time!r} not found")
        if entity == time:
            raise PanelStructureError("entity and time columns must differ")
        if frame[entity].isna().any() or frame[time].isna().any():
            raise PanelStructureError("entity/time index columns must not contain NaN")

        ordered = frame.sort_values([entity, time], kind="stable").reset_index(
            drop=True
        )
        if ordered.duplicated([entity, time]).any():
            raise PanelStructureError(
                "(entity, time) pairs are not unique; aggregate or de-duplicate first"
            )

        self._frame = ordered
        self._entity = entity
        self._time = time
        self._entity_codes, self._entity_labels = pd.factorize(
            ordered[entity], sort=True
        )
        self._time_codes, self._time_labels = pd.factorize(ordered[time], sort=True)

    # -- index access -------------------------------------------------------
    @property
    def entity(self) -> str:
        return self._entity

    @property
    def time(self) -> str:
        return self._time

    @property
    def entity_ids(self) -> np.ndarray:
        """Integer entity codes in ``[0, n_entities)``."""
        return self._entity_codes

    @property
    def time_ids(self) -> np.ndarray:
        """Integer time codes in ``[0, n_periods)``."""
        return self._time_codes

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame

    # -- shape --------------------------------------------------------------
    @property
    def dims(self) -> PanelDims:
        n_entities = len(self._entity_labels)
        n_periods = len(self._time_labels)
        n_obs = len(self._frame)
        return PanelDims(
            n_obs=n_obs,
            n_entities=n_entities,
            n_periods=n_periods,
            balanced=n_obs == n_entities * n_periods,
        )

    @property
    def is_balanced(self) -> bool:
        """``True`` when every entity is observed in every period."""
        return self.dims.balanced

    def counts_per_entity(self) -> np.ndarray:
        """Number of observations ``T_i`` for each entity, ordered by code."""
        return np.bincount(self._entity_codes, minlength=len(self._entity_labels))

    # -- column extraction --------------------------------------------------
    def y(self, column: str) -> np.ndarray:
        return self._column(column)

    def X(self, columns: list[str]) -> np.ndarray:
        if not columns:
            return np.empty((len(self._frame), 0))
        return np.column_stack([self._column(c) for c in columns])

    def _column(self, column: str) -> np.ndarray:
        if column not in self._frame.columns:
            raise PanelStructureError(f"column {column!r} not found")
        return self._frame[column].to_numpy(dtype=float)

    def __repr__(self) -> str:
        d = self.dims
        kind = "balanced" if d.balanced else "unbalanced"
        return (
            f"PanelData(entities={d.n_entities}, periods={d.n_periods}, "
            f"obs={d.n_obs}, {kind})"
        )
