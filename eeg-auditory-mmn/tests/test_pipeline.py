"""End-to-end test on synthetic data shaped like the g.tec recordings."""

import mne
import numpy as np

from eeg_auditory.cleaning_app import SelectionState, build_app, finalize
from eeg_auditory.events import load_annotations_mat, make_sound_annotations, save_annotations_mat
from eeg_auditory.layout import get_eeg_layout
from eeg_auditory.preprocessing import (
    PreprocessingParams,
    build_raw,
    concatenate_blocks,
    default_montage_name,
    pick_active_eeg,
    preprocess_block,
    split_epochs_by_block,
)

SFREQ = 250.0
NAMES = [ch for ch in mne.channels.make_standard_montage(default_montage_name()).ch_names
         if ch not in ("A1", "A2")][:62] + ["A1", "A2"]


def fake_struct(trig_sec, labels, n_sec=60, delay_sec=0.04, marker_ch=10, seed=0):
    rng = np.random.default_rng(seed)
    lay = get_eeg_layout()
    n = int(n_sec * SFREQ)
    y = np.zeros((lay.stim.stop, n))
    y[0] = np.arange(n) / SFREQ
    y[lay.signal_rows] = rng.normal(scale=10, size=(lay.signal_rows.stop - 1, n))  # µV
    for t, lab in zip(trig_sec, labels, strict=True):
        s = int(t * SFREQ)
        d = s + int(delay_sec * SFREQ)
        y[lay.stim.start, s:s + 3] = lab
        y[lay.stim.start + 1, d:d + 3] = 1
        y[1 + marker_ch, d] += 500          # spike at the sound onset
    return {"y": y, "SR": SFREQ}, lay


def test_full_block_pipeline(tmp_path):
    params = PreprocessingParams(fixed_epoch_sec=5.0)
    blocks = {}
    for b, start in ((1, 5.0), (2, 8.0)):
        trig = start + np.arange(20) * 1.5
        struct, lay = fake_struct(trig, [1, 2] * 10, seed=b)
        raw = build_raw(struct, lay, NAMES)
        assert np.abs(raw.get_data(picks="eeg")).max() < 1e-3      # volts
        save_annotations_mat(make_sound_annotations(struct["y"][lay.stim], SFREQ, 0.04),
                             tmp_path / f"b{b}.mat")
        ann = load_annotations_mat(tmp_path / f"b{b}.mat")
        raw_f, ep = preprocess_block(raw, ann, params)

        # Annotations must still point at the sound-onset spike after cropping
        sfreq = raw_f.info["sfreq"]
        spike_ch = raw_f.get_data(picks=[NAMES[10]])[0]
        for onset in raw_f.annotations.onset[:3]:
            s = int(round(onset * sfreq))
            assert np.argmax(np.abs(spike_ch[s - 5:s + 6])) == 5
        blocks[b] = {"raw_filt": raw_f, "epochs_filt": ep}

    raw_cat, ep_cat, order = concatenate_blocks(blocks)
    assert order == [1, 2]

    raw_eeg = pick_active_eeg(raw_cat)
    assert len(raw_eeg.ch_names) == 62

    epochs = mne.Epochs(raw_eeg, tmin=-0.1, tmax=0.5, baseline=None, preload=True,
                        verbose=False)
    assert len(epochs) == 40
    per_block = split_epochs_by_block(epochs, order)
    assert {k: len(v) for k, v in per_block.items()} == {1: 20, 2: 20}

    # Cleaning-app finalize logic (without the browser)
    st = SelectionState(confirmed_ch={"Fz"}, confirmed_ep={1, 2})
    final, _ = finalize(st, raw_eeg, epochs, "epochs")
    assert len(final["epochs"]) == 38
    final, _ = finalize(st, raw_eeg, epochs, "channels")
    assert final["raw"].info["bads"] == ["Fz"]

    app, result = build_app(raw_eeg, ep_cat.copy().pick(raw_eeg.ch_names))
    assert result == {} and app.layout is not None
