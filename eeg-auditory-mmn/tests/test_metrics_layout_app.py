import numpy as np
import pytest

from eeg_auditory.cleaning_app import SelectionState, create_figures
from eeg_auditory.layout import get_eeg_layout
from eeg_auditory.metrics import METRICS, compute_metric, compute_metrics


def test_layout_matches_original_rows():
    lay = get_eeg_layout()
    assert lay.signal_rows == slice(1, 68)     # rows used for the Raw object
    assert lay.stim == slice(69, 71)           # trigger + sound rows
    assert len(lay.names) == len(lay.types) == 67
    assert lay.aux_names == ["EOG1", "EOG2", "ECG1"]


@pytest.mark.parametrize("metric", METRICS)
def test_all_metrics_shapes(metric):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(7, 5, 50))
    ch, ep, heat = compute_metrics(data, metric)
    assert ch.shape == (5,) and ep.shape == (7,) and heat.shape == (5, 7)


def test_tuple_axis_matches_numpy():
    data = np.random.default_rng(1).normal(size=(4, 3, 20))
    np.testing.assert_allclose(compute_metric(data, "var", (0, 2)), data.var(axis=(0, 2)))
    np.testing.assert_allclose(compute_metric(data, "maxabs", (1, 2)),
                               np.abs(data).max(axis=(1, 2)))


def test_selection_toggle_and_confirm():
    s = SelectionState()
    s.toggle_channels(["Fz", "Cz"])
    s.toggle_channels(["Cz"])                  # second click deselects
    s.toggle_epochs([3])
    assert s.selected_ch == {"Fz"} and s.selected_ep == {3}
    s.confirm()
    assert s.confirmed_ch == {"Fz"} and s.confirmed_ep == {3}
    assert not s.selected_ch and not s.selected_ep
    assert SelectionState.from_store(s.to_store()) == s


def test_create_figures_runs():
    data = np.random.default_rng(2).normal(size=(4, 3, 10))
    figs = create_figures(data, ["a", "b", "c"], [1, 2, 4], {"b"}, {2}, "var")
    assert len(figs) == 3
