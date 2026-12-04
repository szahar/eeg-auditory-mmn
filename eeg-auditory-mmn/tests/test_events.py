import numpy as np
import pytest

from eeg_auditory.events import (
    block_delays,
    extract_sound_onsets,
    extract_trigger_events,
    get_onsets,
    make_sound_annotations,
    reconstruct_sound_onsets,
    repair_missing_sound_onsets,
)

SFREQ = 1000.0


def make_stim(trig_samples, labels, delay=50, n=20000, pulse=5, drop=()):
    stim = np.zeros((2, n))
    for k, (s, lab) in enumerate(zip(trig_samples, labels, strict=True)):
        stim[0, s:s + pulse] = lab
        if k not in drop:
            stim[1, s + delay:s + delay + pulse] = 1
    return stim


def test_get_onsets():
    assert get_onsets([0, 1, 1, 0, 0, 1, 0, 1]).tolist() == [1, 5, 7]
    assert get_onsets(np.zeros(5)).size == 0


def test_extract_trigger_events_sorted():
    stim = make_stim([100, 1000, 2000], [2, 1, 2])
    s, lab = extract_trigger_events(stim)
    assert s.tolist() == [100, 1000, 2000]
    assert lab.tolist() == [2, 1, 2]


def test_block_delays_and_mismatch():
    stim = make_stim([100, 1000, 2000], [1, 1, 2], delay=40)
    np.testing.assert_allclose(block_delays(stim, SFREQ), 0.04)
    assert block_delays(make_stim([100, 1000], [1, 2], drop=(1,)), SFREQ) is None


def test_reconstruct_fills_missing():
    trig = [100, 1000, 2000, 3000]
    stim = make_stim(trig, [1, 2, 1, 2], delay=50, drop=(2,))
    t, lab = extract_trigger_events(stim)
    onsets, labels = reconstruct_sound_onsets(t, lab, extract_sound_onsets(stim), SFREQ, 0.05)
    assert onsets.tolist() == [150, 1050, 2050, 3050]
    assert labels.tolist() == [1, 2, 1, 2]


def test_reconstruct_errors():
    with pytest.raises(ValueError):
        reconstruct_sound_onsets([100], [1], [150, 160], SFREQ, 0.05)
    with pytest.raises(RuntimeError):
        reconstruct_sound_onsets([100, 1000], [1, 2], [150], SFREQ, None)


def test_repair_uses_within_block_median():
    trig = [100, 1000, 2000]
    stim = make_stim(trig, [1, 2, 1], delay=30, drop=(1,))
    t, lab = extract_trigger_events(stim)
    onsets, _ = repair_missing_sound_onsets(t, lab, extract_sound_onsets(stim), SFREQ)
    assert onsets.tolist() == [130, 1030, 2030]


def test_make_sound_annotations():
    stim = make_stim([100, 1000], [1, 2], delay=50)
    ann = make_sound_annotations(stim, SFREQ, 0.05)
    np.testing.assert_allclose(ann.onset, [0.15, 1.05])
    assert list(ann.description) == ["1", "2"]


# ---------------------------------------------------------------- create_block_annotations
from eeg_auditory.events import create_block_annotations  # noqa: E402


def test_block_annotations_counts_match_drop_first():
    stim = make_stim([100, 1000, 2000], [1, 2, 1], delay=50)
    ann = create_block_annotations(stim, SFREQ, reference_delay=lambda: pytest.fail("not needed"))
    np.testing.assert_allclose(ann.onset, [1.05, 2.05])        # first event dropped
    np.testing.assert_allclose(ann.duration, 0.1)
    assert list(ann.description) == ["2", "1"]


def test_block_annotations_uses_reference_delay():
    stim = make_stim([100, 1000, 2000, 3000], [1, 2, 1, 2], delay=50, drop=(2,))
    ann = create_block_annotations(stim, SFREQ, reference_delay=0.06)
    np.testing.assert_allclose(ann.onset, [1.05, 2.06, 3.05])  # reconstructed with 60 ms


def test_block_annotations_within_block_fallback():
    stim = make_stim([100, 1000, 2000, 3000], [1, 2, 1, 2], delay=30, drop=(2,))
    ann = create_block_annotations(stim, SFREQ, reference_delay=None)
    np.testing.assert_allclose(ann.onset, [1.03, 2.03, 3.03])


def test_annotation_mat_roundtrip_both_formats(tmp_path):
    import mne
    from scipy.io import savemat

    from eeg_auditory.events import load_annotations_mat, save_annotations_mat

    ann = mne.Annotations([1.0, 2.5], [0.1, 0.1], ["1", "2"])
    save_annotations_mat(ann, tmp_path / "a.mat")
    back = load_annotations_mat(tmp_path / "a.mat")
    np.testing.assert_allclose(back.onset, ann.onset)
    assert list(back.description) == ["1", "2"]

    cell = np.empty((2,), dtype=object)
    cell[:] = ["1", "2"]
    savemat(tmp_path / "b.mat", {"onset_sec": ann.onset, "duration": ann.duration, "description": cell})
    assert list(load_annotations_mat(tmp_path / "b.mat").description) == ["1", "2"]
