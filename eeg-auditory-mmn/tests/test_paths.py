import numpy as np

from eeg_auditory.paths import SubjectPaths, read_json, write_json


def test_subject_paths(tmp_path):
    p = SubjectPaths(tmp_path, 3).mkdirs()
    assert p.root == tmp_path / "sub-03" and p.figures.is_dir()
    assert p.cleaned_epochs.name == "sub-03_cleaned-epo.fif"
    assert p.condition_evokeds("P").name == "sub-03_P-ave.fif"


def test_json_numpy(tmp_path):
    write_json(tmp_path / "x.json", {"n": np.int64(5), "a": np.arange(3), "f": np.float32(0.5)})
    assert read_json(tmp_path / "x.json") == {"n": 5, "a": [0, 1, 2], "f": 0.5}
