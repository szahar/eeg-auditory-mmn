"""First opening creates annotations + renames; later openings only load them."""

import numpy as np

from eeg_auditory import io
from eeg_auditory.layout import get_eeg_layout

SFREQ = 250.0


def fake_eeg(drop=()):
    lay = get_eeg_layout()
    n = int(30 * SFREQ)
    y = np.zeros((lay.stim.stop, n))
    for k, t in enumerate(np.arange(2, 28, 1.0)):
        s = int(t * SFREQ)
        y[lay.stim.start, s:s + 3] = 2 if k % 5 == 0 else 1
        if k not in drop:
            y[lay.stim.start + 1, s + 10:s + 13] = 1
    return {"y": y, "SR": SFREQ}


def setup(tmp_path):
    raw = tmp_path / "Raw"
    for subj in (1, 2, 3):
        d = raw / f"Subject{subj}"
        d.mkdir(parents=True)
        (d / "EEG_RestingState_01_06_2026_10_00_00.mat").write_bytes(b"")
        (d / "EEG_AudioStimulation_01_06_2026_11_00_00.mat").write_bytes(b"")
        (d / "EEG_AudioStimulation_01_06_2026_12_00_00.mat").write_bytes(b"")
    return raw


def load(raw, subjects=None):
    records = io.discover_recordings(raw)
    sf = {}
    for r in records:
        if "block" in r and (subjects is None or r["subject"] in subjects):
            drop = (4,) if (r["subject"], r["block"]) in {(1, 2), (3, 3)} else ()
            sf.setdefault(r["subject"], {})[r["block"]] = {
                "condition": io.detect_condition(r["name"]),
                "eeg_data": fake_eeg(drop), "file": r["file"],
            }
    return records, sf


def test_first_run_creates_then_second_run_loads(tmp_path):
    raw, annot_root = setup(tmp_path), tmp_path / "annotations"

    records, sf = load(raw)
    s1 = io.prepare_annotations(records, sf, annot_root, group_delay_subjects=(1,))
    assert sorted(s1["created"]) == [(s, b) for s in (1, 2, 3) for b in (2, 3)]
    assert all(io.is_renamed(f) for f in raw.rglob("*.mat"))
    files = sorted(annot_root.iterdir())
    assert len(files) == 6
    mtimes = [f.stat().st_mtime_ns for f in files]

    # Subject 1 block 2 missed a sound: reconstructed from the group delay (40 ms)
    ann = sf[1][2]["annotations"]
    assert len(ann) == 25                       # 26 triggers, first dropped
    np.testing.assert_allclose(np.diff(ann.onset), 1.0, atol=1e-9)  # 1 s SOA kept

    records, sf = load(raw)
    s2 = io.prepare_annotations(records, sf, annot_root, group_delay_subjects=(1,))
    assert s2["created"] == [] and len(s2["loaded"]) == 6
    assert [f.stat().st_mtime_ns for f in sorted(annot_root.iterdir())] == mtimes
    assert len(sf[1][2]["annotations"]) == 25


def test_unloaded_subjects_are_not_renamed(tmp_path):
    raw, annot_root = setup(tmp_path), tmp_path / "annotations"
    records, sf = load(raw, subjects={2})
    io.prepare_annotations(records, sf, annot_root, group_delay_subjects=())
    renamed = {f.parent.name for f in raw.rglob("*.mat") if io.is_renamed(f)}
    assert renamed == {"Subject2"}
