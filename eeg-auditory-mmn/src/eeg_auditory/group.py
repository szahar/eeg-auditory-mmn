"""Group-level statistics on subject evoked responses.

Data arrays follow the MNE convention for cluster tests:
``(n_subjects, n_times, n_channels)``.
"""

from __future__ import annotations

import logging

import mne
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# =============================================================================
# Data handling
# =============================================================================
def stack_evokeds(evokeds: list[mne.Evoked], ch_names: list[str] | None = None) -> np.ndarray:
    """Stack evokeds into ``(subjects, times, channels)``, in a common channel order."""
    ch_names = ch_names or evokeds[0].ch_names
    out = []
    for ev in evokeds:
        if ev.ch_names != list(ch_names):
            missing = set(ch_names) - set(ev.ch_names)
            if missing:
                raise ValueError(f"Evoked '{ev.comment}' lacks channels {sorted(missing)}")
            ev = ev.copy().reorder_channels(list(ch_names))
        if not np.allclose(ev.times, evokeds[0].times):
            raise ValueError("Evoked responses have different time axes.")
        out.append(ev.data.T)
    return np.stack(out)


def assign_block_conditions(blocks_with_epochs: list[int], conditions: list[str]) -> dict:
    """Map block numbers to conditions.

    ``conditions`` lists the condition of each *auditory* block in recording
    order (e.g. ``["P", "M", "P", "M"]``); ``blocks_with_epochs`` are the block
    numbers that contain auditory epochs, in the same order.
    """
    blocks = sorted(blocks_with_epochs)
    if len(blocks) != len(conditions):
        raise ValueError(
            f"{len(blocks)} auditory blocks ({blocks}) but {len(conditions)} "
            f"conditions in the map ({conditions})."
        )
    out: dict = {}
    for block, cond in zip(blocks, conditions, strict=True):
        out.setdefault(cond, []).append(block)
    return out


def mean_sem(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of the mean across ``axis`` (NaN SEM if n = 1)."""
    x = np.asarray(x)
    n = x.shape[axis]
    sem = x.std(axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.full(np.delete(x.shape, axis), np.nan)
    return x.mean(axis=axis), sem


def gfp(x: np.ndarray, ch_axis: int = -1) -> np.ndarray:
    """Global field power (standard deviation across channels)."""
    return np.std(x, axis=ch_axis)


def cohens_dz(values: np.ndarray) -> tuple[float, float]:
    """Cohen's d_z (mean / SD of the per-subject values) and Hedges' g correction."""
    values = np.asarray(values, dtype=float)
    n = values.size
    sd = values.std(ddof=1) if n > 1 else np.nan
    d = values.mean() / sd if sd and sd > 0 else np.nan
    g = d * (1 - 3 / (4 * (n - 1) - 1)) if n > 2 else np.nan
    return float(d), float(g)


def fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaNs are kept as NaN."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = stats.false_discovery_control(p[ok], method="bh")
    return q


# =============================================================================
# Cluster-based permutation test
# =============================================================================
def cluster_test(
    X: np.ndarray,
    info: mne.Info,
    times: np.ndarray,
    window: tuple[float, float],
    n_permutations: int = 4096,
    alpha: float = 0.05,
    seed: int = 42,
    tail: int = 0,
    name: str = "",
) -> dict:
    """Spatio-temporal cluster permutation test of ``X`` against zero.

    ``X`` is ``(subjects, times, channels)`` (e.g. MMN, or MMN_A - MMN_B for a
    paired comparison). Only ``window`` (s) is tested.

    Returns a dict with the MNE outputs, the tested times and a table with one
    row per cluster: p-value, polarity, time extent, number of channels, the
    time point with most channels, mean amplitude (µV) and Cohen's d_z /
    Hedges' g of the per-subject cluster means.
    """
    from mne.channels import find_ch_adjacency
    from mne.stats import spatio_temporal_cluster_1samp_test

    adjacency, adj_names = find_ch_adjacency(info, ch_type="eeg")
    if X.shape[2] != len(adj_names):
        raise ValueError(f"{X.shape[2]} channels in the data but {len(adj_names)} in the adjacency.")

    mask = (times >= window[0]) & (times <= window[1])
    Xw, tw = X[:, mask, :], times[mask]
    T_obs, clusters, pvals, H0 = spatio_temporal_cluster_1samp_test(
        Xw, adjacency=adjacency, n_permutations=n_permutations, tail=tail,
        out_type="indices", seed=seed, verbose=False,
    )

    rows = []
    for i, ((t_idx, ch_idx), p) in enumerate(zip(clusters, pvals, strict=True)):
        mean_t = T_obs[t_idx, ch_idx].mean()
        subj_means = Xw[:, t_idx, ch_idx].mean(axis=1)
        d, g = cohens_dz(subj_means)
        t_unique, n_ch = np.unique(t_idx, return_counts=True)
        best = t_unique[np.argmax(n_ch)]
        rows.append({
            "analysis": name, "cluster": i + 1, "p": p, "significant": p < alpha,
            "polarity": "positive" if mean_t > 0 else "negative",
            "mean_t": mean_t, "t_start_ms": tw[t_idx].min() * 1e3, "t_end_ms": tw[t_idx].max() * 1e3,
            "n_channels": np.unique(ch_idx).size,
            "max_channels_time_ms": tw[best] * 1e3, "max_channels": int(n_ch.max()),
            "mean_amplitude_uV": subj_means.mean() * 1e6, "cohen_dz": d, "hedges_g": g,
            "n_subjects": X.shape[0],
        })
    table = pd.DataFrame(rows, columns=[
        "analysis", "cluster", "p", "significant", "polarity", "mean_t", "t_start_ms",
        "t_end_ms", "n_channels", "max_channels_time_ms", "max_channels",
        "mean_amplitude_uV", "cohen_dz", "hedges_g", "n_subjects"])
    n_sig = int(table["significant"].sum()) if len(table) else 0
    logger.info("[CLUSTER] %s: %d cluster(s), %d significant (n = %d)",
                name, len(table), n_sig, X.shape[0])
    return {"name": name, "T_obs": T_obs, "clusters": clusters, "pvals": pvals, "H0": H0,
            "times": tw, "table": table, "alpha": alpha}


def cluster_masks(result: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean ``(times, channels)`` masks of the significant positive / negative clusters."""
    T = result["T_obs"]
    pos, neg = np.zeros(T.shape, bool), np.zeros(T.shape, bool)
    for (t_idx, ch_idx), p in zip(result["clusters"], result["pvals"], strict=True):
        if p < result["alpha"]:
            target = pos if T[t_idx, ch_idx].mean() > 0 else neg
            target[t_idx, ch_idx] = True
    return pos, neg


def cluster_topography(result: dict, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean T of each channel over its own time points in cluster ``i`` (0-based) and the channel mask."""
    t_idx, ch_idx = result["clusters"][i]
    topo = np.zeros(result["T_obs"].shape[1])
    for ch in np.unique(ch_idx):
        topo[ch] = result["T_obs"][t_idx[ch_idx == ch], ch].mean()
    mask = np.zeros_like(topo, dtype=bool)
    mask[np.unique(ch_idx)] = True
    return topo, mask


# =============================================================================
# Univariate tests
# =============================================================================
def pointwise_ttests(a: np.ndarray, b: np.ndarray, times, ch_names, channels, label="") -> pd.DataFrame:
    """Paired t-test ``a`` vs ``b`` at every time point of each channel in ``channels``.

    FDR (Benjamini-Hochberg) correction across time points, separately per channel.
    """
    rows = []
    for ch in channels:
        k = ch_names.index(ch)
        res = stats.ttest_rel(a[:, :, k], b[:, :, k], axis=0, nan_policy="omit")
        q = fdr(res.pvalue)
        for t in range(len(times)):
            rows.append({
                "comparison": label, "channel": ch, "time_ms": times[t] * 1e3,
                "mean_a_uV": a[:, t, k].mean() * 1e6, "mean_b_uV": b[:, t, k].mean() * 1e6,
                "t": res.statistic[t], "p": res.pvalue[t], "q": q[t],
            })
    return pd.DataFrame(rows)


def peak_window_tests(conds: dict, times, ch_names, channels, search=(0.05, 0.30),
                      half_width=0.02) -> pd.DataFrame:
    """Mean-amplitude tests around each channel's grand-average MMN peak.

    ``conds`` maps condition -> ``{"standard": X, "deviant": X}`` (balanced
    trials). For each channel, the peak latency is the most negative point of
    the MMN averaged over subjects and conditions in ``search``; amplitudes are
    averaged over ``peak ± half_width`` per subject. Tests: deviant vs standard
    per condition (paired t), and the MMN difference between the first two
    conditions. FDR across channels, per test.
    """
    names = list(conds)
    search_mask = (times >= search[0]) & (times <= search[1])
    rows = []
    for ch in channels:
        k = ch_names.index(ch)
        mmns = [conds[c]["deviant"][:, :, k] - conds[c]["standard"][:, :, k] for c in names]
        grand = np.concatenate(mmns).mean(axis=0)
        peak = times[search_mask][np.argmin(grand[search_mask])]
        win = (times >= peak - half_width) & (times <= peak + half_width)
        row = {"channel": ch, "peak_latency_ms": peak * 1e3}
        amp_mmn = {}
        for c in names:
            dev = conds[c]["deviant"][:, win, k].mean(axis=1)
            std = conds[c]["standard"][:, win, k].mean(axis=1)
            res = stats.ttest_rel(dev, std)
            d, _ = cohens_dz(dev - std)
            row.update({f"{c}_standard_uV": std.mean() * 1e6, f"{c}_deviant_uV": dev.mean() * 1e6,
                        f"{c}_t": res.statistic, f"{c}_p": res.pvalue, f"{c}_dz": d})
            amp_mmn[c] = dev - std
        if len(names) >= 2:
            a, b = names[:2]
            res = stats.ttest_rel(amp_mmn[a], amp_mmn[b])
            row.update({f"{a}-{b}_mmn_uV": (amp_mmn[a] - amp_mmn[b]).mean() * 1e6,
                        f"{a}-{b}_t": res.statistic, f"{a}-{b}_p": res.pvalue,
                        f"{a}-{b}_dz": cohens_dz(amp_mmn[a] - amp_mmn[b])[0]})
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in [c for c in df.columns if c.endswith("_p")]:
        df[col[:-2] + "_q"] = fdr(df[col])
    return df


def subject_peaks(mmn: dict[str, list[mne.Evoked]], subjects: list[int], channels,
                  window=(0.10, 0.30)) -> pd.DataFrame:
    """Most negative MMN value of the average over ``channels``, per subject and condition."""
    rows = []
    for cond, evokeds in mmn.items():
        for subj, ev in zip(subjects, evokeds, strict=True):
            picks = [ch for ch in channels if ch in ev.ch_names]
            wave = ev.copy().pick(picks).data.mean(axis=0)
            mask = (ev.times >= window[0]) & (ev.times <= window[1])
            i = np.argmin(wave[mask])
            rows.append({"subject": subj, "condition": cond,
                         "peak_latency_ms": round(float(ev.times[mask][i] * 1e3), 1),
                         "peak_amplitude_uV": round(float(wave[mask][i] * 1e6), 3),
                         "channels": " ".join(picks)})
    return pd.DataFrame(rows).sort_values(["subject", "condition"], ignore_index=True)


def long_format(X: np.ndarray, subjects, times, ch_names, **labels) -> pd.DataFrame:
    """``(subjects, times, channels)`` -> long table (subject, time_ms, channel, value_uV)."""
    n_s, n_t, n_c = X.shape
    df = pd.DataFrame({
        "subject": np.repeat(subjects, n_t * n_c),
        "time_ms": np.tile(np.repeat(np.round(times * 1e3, 3), n_c), n_s),
        "channel": np.tile(ch_names, n_s * n_t),
        "value_uV": X.reshape(-1) * 1e6,
    })
    for k, v in labels.items():
        df.insert(1, k, v)
    return df
