import pandas as pd
import pytest

from panelkit.data import PanelData
from panelkit.exceptions import PanelStructureError


def test_dims_balanced(fe_panel):
    pd_obj = PanelData(fe_panel, entity="firm", time="year")
    dims = pd_obj.dims
    assert dims.n_entities == 60
    assert dims.n_periods == 8
    assert dims.n_obs == 480
    assert dims.balanced is True


def test_dims_unbalanced(unbalanced_panel):
    pd_obj = PanelData(unbalanced_panel, entity="firm", time="year")
    assert pd_obj.dims.balanced is False


def test_duplicate_index_rejected(fe_panel):
    dup = pd.concat([fe_panel, fe_panel.iloc[:1]], ignore_index=True)
    with pytest.raises(PanelStructureError):
        PanelData(dup, entity="firm", time="year")


def test_missing_entity_column(fe_panel):
    with pytest.raises(PanelStructureError):
        PanelData(fe_panel, entity="nope", time="year")


def test_counts_per_entity(fe_panel):
    pd_obj = PanelData(fe_panel, entity="firm", time="year")
    counts = pd_obj.counts_per_entity()
    assert counts.sum() == 480
    assert (counts == 8).all()


def test_repr(fe_panel):
    pd_obj = PanelData(fe_panel, entity="firm", time="year")
    assert "balanced" in repr(pd_obj)


def test_is_balanced_property(fe_panel, unbalanced_panel):
    assert PanelData(fe_panel, entity="firm", time="year").is_balanced is True
    assert PanelData(unbalanced_panel, entity="firm", time="year").is_balanced is False


def test_nan_index_rejected(fe_panel):
    bad = fe_panel.copy()
    bad.loc[0, "firm"] = None
    with pytest.raises(PanelStructureError):
        PanelData(bad, entity="firm", time="year")
