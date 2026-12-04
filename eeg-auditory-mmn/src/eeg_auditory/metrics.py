"""Summary metrics used to spot bad channels and epochs."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

METRICS = ("maxabs", "var", "zvalue", "std", "db", "mad", "1/var",
           "min", "max", "range", "kurtosis")


def _flatten_axes(data: np.ndarray, axis) -> np.ndarray:
    """Move the reduction axes to the end and merge them into one axis."""
    axes = (axis,) if np.isscalar(axis) else tuple(axis)
    axes = tuple(a % data.ndim for a in axes)
    keep = [a for a in range(data.ndim) if a not in axes]
    moved = np.moveaxis(data, axes, range(data.ndim - len(axes), data.ndim))
    return moved.reshape([data.shape[a] for a in keep] + [-1])


def compute_metric(data: np.ndarray, metric: str, axis) -> np.ndarray:
    """Reduce ``data`` over ``axis`` (int or tuple) with the given metric.

    ``"zvalue"`` is the mean absolute z-score of the samples, computed within
    the reduced axes.
    """
    x = _flatten_axes(np.asarray(data), axis)

    if metric == "var":
        return x.var(axis=-1)
    if metric == "std":
        return x.std(axis=-1)
    if metric == "db":
        return 10 * np.log10(x.var(axis=-1))
    if metric == "1/var":
        return 1 / x.var(axis=-1)
    if metric == "mad":
        return np.median(np.abs(x - np.median(x, axis=-1, keepdims=True)), axis=-1)
    if metric == "min":
        return x.min(axis=-1)
    if metric == "max":
        return x.max(axis=-1)
    if metric == "maxabs":
        return np.abs(x).max(axis=-1)
    if metric == "range":
        return np.ptp(x, axis=-1)
    if metric == "kurtosis":
        return kurtosis(x, axis=-1)
    if metric == "zvalue":
        z = (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)
        return np.abs(z).mean(axis=-1)
    raise ValueError(f"Unknown metric {metric!r}; choose from {METRICS}")


def compute_metrics(data: np.ndarray, metric: str):
    """Per-channel, per-epoch and channel x epoch metric for ``(epochs, channels, times)`` data.

    Returns
    -------
    ch_metric : (n_channels,)
    ep_metric : (n_epochs,)
    heat_matrix : (n_channels, n_epochs)
    """
    return (
        compute_metric(data, metric, axis=(0, 2)),
        compute_metric(data, metric, axis=(1, 2)),
        compute_metric(data, metric, axis=2).T,
    )
