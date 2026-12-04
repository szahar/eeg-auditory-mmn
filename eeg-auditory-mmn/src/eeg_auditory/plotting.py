"""Plotting helpers for subject and group results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import mne
import numpy as np

from .group import cluster_masks, cluster_topography, mean_sem

# Head sphere fitted to the g.tec cap on the standard 10-20 montage.
SPHERE = (0, 0.02, 0, 0.11)
TOPO_KW = dict(sphere=SPHERE, contours=0, ch_type="eeg", sensors=False, extrapolate="head")


def _decorate(ax, ylabel="Amplitude (µV)"):
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6, ls="--")
    ax.set(xlabel="Time (ms)", ylabel=ylabel)
    ax.grid(alpha=0.2)


def plot_mean_sem(ax, times, curves: dict, ylabel="Amplitude (µV)", scale=1e6, styles=None):
    """Plot ``{label: (subjects, times) array}`` as mean ± SEM bands."""
    styles = styles or {}
    for label, data in curves.items():
        m, s = mean_sem(np.asarray(data) * scale)
        (line,) = ax.plot(times * 1e3, m, label=f"{label} (n={len(data)})", **styles.get(label, {}))
        if np.all(np.isfinite(s)):
            ax.fill_between(times * 1e3, m - s, m + s, color=line.get_color(), alpha=0.2, lw=0)
    _decorate(ax, ylabel)
    ax.legend(fontsize=8, frameon=False)
    return ax


def plot_cluster(result: dict, i: int, X: np.ndarray, times: np.ndarray, info: mne.Info):
    """Topography of cluster ``i`` (0-based; mean T, cluster channels marked) and the
    mean ± SEM waveform of its channels over the full epoch."""
    row = result["table"].iloc[i]
    topo, mask = cluster_topography(result, i)
    vmax = np.abs(topo[mask]).max() or 1.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
    im, _ = mne.viz.plot_topomap(
        topo, info, axes=axes[0], show=False, contours=0, sphere=SPHERE, extrapolate="head",
        cmap="RdBu_r", vlim=(-vmax, vmax), mask=mask,
        mask_params=dict(marker="o", markerfacecolor="w", markeredgecolor="k", markersize=5))
    fig.colorbar(im, ax=axes[0], shrink=0.8).set_label("mean T")
    axes[0].set_title(f"{int(row.n_channels)} channels")

    ch = np.flatnonzero(mask)
    plot_mean_sem(axes[1], times, {result["name"]: X[:, :, ch].mean(axis=2)},
                  styles={result["name"]: dict(color="k")})
    axes[1].axvspan(row.t_start_ms, row.t_end_ms, color="tab:blue", alpha=0.15, label="cluster")
    axes[1].set_title("Average of the cluster channels")
    fig.suptitle(f"{result['name']} - cluster {int(row.cluster)} | {row.t_start_ms:.0f}-"
                 f"{row.t_end_ms:.0f} ms | {row.polarity} | p = {row.p:.4f} | "
                 f"d_z = {row.cohen_dz:.2f}")
    fig.tight_layout()
    return fig


def plot_cluster_counts(result: dict):
    """Number of electrodes in significant positive / negative clusters over time."""
    pos, neg = cluster_masks(result)
    t = result["times"] * 1e3
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax, m, title in ((axes[0], pos, "positive"), (axes[1], neg, "negative")):
        counts = m.sum(axis=1)
        ax.fill_between(t, 0, counts, color="k", alpha=0.25)
        ax.plot(t, counts, color="k", lw=1)
        ax.set(ylabel="# electrodes", title=f"{result['name']} - significant {title} clusters",
               xlim=(t[0], t[-1]), ylim=(0, max(1, m.shape[1])))
        ax.grid(axis="y", alpha=0.2)
    axes[1].set_xlabel("Time (ms)")
    fig.tight_layout()
    return fig


def plot_pointwise(curves_by_channel: dict, times, sig_by_channel: dict, title: str):
    """One panel per channel: mean waveforms plus a bar marking significant time points.

    ``curves_by_channel[ch]`` is ``{label: (subjects, times)}``; ``sig_by_channel[ch]``
    a boolean array over ``times``.
    """
    chans = list(curves_by_channel)
    fig, axes = plt.subplots(len(chans), 1, figsize=(11, 2.6 * len(chans)), squeeze=False,
                             sharex=True)
    for ax, ch in zip(axes[:, 0], chans, strict=True):
        plot_mean_sem(ax, times, curves_by_channel[ch])
        lo, hi = ax.get_ylim()
        y = lo - 0.06 * (hi - lo)
        sig = np.asarray(sig_by_channel[ch], bool)
        ax.plot(times[[0, -1]] * 1e3, [y, y], color="lightgrey", lw=2, clip_on=False)
        if sig.any():
            ax.scatter(times[sig] * 1e3, np.full(sig.sum(), y), color="red", marker="|",
                       s=60, clip_on=False)
        ax.set_ylim(y - 0.04 * (hi - lo), hi)
        ax.set_title(ch, fontsize=10)
        ax.set_xlabel("")
    axes[-1, 0].set_xlabel("Time (ms)")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / (2.6 * len(chans))))
    return fig
