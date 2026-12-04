import mne
import numpy as np
import pytest

from eeg_auditory import group
from eeg_auditory.preprocessing import default_montage_name

SFREQ = 250.0
TIMES = np.arange(-0.1, 0.5 + 1e-9, 1 / SFREQ)


@pytest.fixture(scope="module")
def info():
    names = [c for c in mne.channels.make_standard_montage(default_montage_name()).ch_names
             if c not in ("A1", "A2")][:62]
    inf = mne.create_info(names, SFREQ, "eeg")
    inf.set_montage(default_montage_name())
    return inf


def fake_mmn(info, n_subj=14, amp=3e-6, seed=0):
    """Subjects x times x channels with a fronto-central negativity at 150-250 ms."""
    rng = np.random.default_rng(seed)
    pos = np.array([info["chs"][k]["loc"][:3] for k in range(len(info.ch_names))])
    fz = pos[info.ch_names.index("Fz")]
    spatial = np.exp(-np.linalg.norm(pos - fz, axis=1) ** 2 / (2 * 0.05 ** 2))
    temporal = np.exp(-((TIMES - 0.2) ** 2) / (2 * 0.03 ** 2))
    signal = -amp * np.outer(temporal, spatial)
    return signal[None] + rng.normal(scale=1.5e-6, size=(n_subj, TIMES.size, len(info.ch_names)))


def test_assign_block_conditions():
    assert group.assign_block_conditions([2, 3, 4, 5], ["P", "M", "P", "M"]) == {"P": [2, 4], "M": [3, 5]}
    with pytest.raises(ValueError):
        group.assign_block_conditions([2, 3], ["P", "M", "P"])


def test_effect_sizes_and_fdr():
    d, g = group.cohens_dz(np.array([1.0, 2.0, 3.0, 4.0]))
    assert d == pytest.approx(2.5 / np.std([1, 2, 3, 4], ddof=1))
    assert abs(g) < abs(d)
    q = group.fdr([0.01, 0.04, np.nan, 0.03])
    assert np.isnan(q[2]) and np.all(q[~np.isnan(q)] >= [0.01, 0.04, 0.03])


def test_stack_reorders_channels(info):
    data = np.random.default_rng(0).normal(size=(len(info.ch_names), TIMES.size))
    ev = mne.EvokedArray(data, info, tmin=TIMES[0])
    shuffled = ev.copy().reorder_channels(ev.ch_names[::-1])
    X = group.stack_evokeds([ev, shuffled], ev.ch_names)
    np.testing.assert_allclose(X[0], X[1])


def test_cluster_test_finds_effect_only_where_present(info):
    with_effect = fake_mmn(info, seed=1)
    without = fake_mmn(info, amp=0.0, seed=2)
    res = group.cluster_test(with_effect, info, TIMES, (0.1, 0.3), n_permutations=500, name="P")
    sig = res["table"][res["table"]["significant"]]
    assert len(sig) >= 1
    best = sig.sort_values("p").iloc[0]
    assert best.polarity == "negative" and best.cohen_dz < -1
    assert 150 <= best.max_channels_time_ms <= 250
    pos, neg = group.cluster_masks(res)
    assert neg.any() and not pos.any()
    topo, mask = group.cluster_topography(res, int(best.cluster) - 1)
    assert mask[info.ch_names.index("Fz")] and topo[mask].mean() < 0

    res0 = group.cluster_test(without, info, TIMES, (0.1, 0.3), n_permutations=500, name="M")
    assert res0["table"]["significant"].sum() == 0


def test_univariate_tests(info):
    ch = info.ch_names
    mmn_p, mmn_m = fake_mmn(info, seed=3), fake_mmn(info, amp=0.0, seed=4)
    std = np.random.default_rng(5).normal(scale=1e-6, size=mmn_p.shape)
    conds = {"P": {"standard": std, "deviant": std + mmn_p},
             "M": {"standard": std, "deviant": std + mmn_m}}

    peaks = group.peak_window_tests(conds, TIMES, ch, ["Fz", "Cz"])
    fz = peaks.set_index("channel").loc["Fz"]
    assert 150 <= fz.peak_latency_ms <= 250
    assert fz.P_p < 0.001 and fz.M_p > 0.01 and fz["P-M_p"] < 0.001
    assert {"P_q", "M_q", "P-M_q"} <= set(peaks.columns)

    pw = group.pointwise_ttests(mmn_p, mmn_m, TIMES, ch, ["Fz"], label="P-M")
    sig_times = pw.loc[pw["q"] < 0.05, "time_ms"]
    assert len(sig_times) and sig_times.between(100, 300).all()


def test_subject_peaks_and_long_format(info):
    X = fake_mmn(info, n_subj=3, amp=5e-6, seed=6)
    evs = [mne.EvokedArray(x.T, info, tmin=TIMES[0]) for x in X]
    df = group.subject_peaks({"P": evs}, [2, 5, 9], ["Fz", "FCz", "Cz"])
    assert df["subject"].tolist() == [2, 5, 9]
    assert df["peak_latency_ms"].between(150, 250).all()

    long = group.long_format(X[:, :5, :2], [2, 5, 9], TIMES[:5], info.ch_names[:2], condition="P")
    assert len(long) == 3 * 5 * 2
    assert long["subject"].unique().tolist() == [2, 5, 9]
    assert long.loc[1, "channel"] == info.ch_names[1]
    assert long.loc[0, "value_uV"] == pytest.approx(X[0, 0, 0] * 1e6)
