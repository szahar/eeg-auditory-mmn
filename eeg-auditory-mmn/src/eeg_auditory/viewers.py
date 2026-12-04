"""Matplotlib browser for visual inspection of epochs (use with ``%matplotlib qt``)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider


def browse_epochs(epochs, n_visible_ch: int = 20, title: str = ""):
    """Scroll through epochs (bottom slider) and channel pages (right slider).

    Returns ``(fig, sliders)``. Keep a reference to the returned objects:
    matplotlib widgets stop responding once they are garbage-collected.
    """
    data = epochs.get_data()                      # (n_epochs, n_channels, n_times)
    ch_names = epochs.ch_names
    times = epochs.times
    n_epochs, n_channels, _ = data.shape
    n_visible_ch = min(n_visible_ch, n_channels)
    n_pages = int(np.ceil(n_channels / n_visible_ch))
    epoch_dur = epochs.tmax - epochs.tmin + 1 / epochs.info["sfreq"]

    fig, axes = plt.subplots(n_visible_ch, 1, figsize=(12, 0.6 * n_visible_ch + 2),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.12, right=0.85, bottom=0.12, top=0.94, hspace=0.3)
    lines = [ax.plot(times, np.zeros_like(times), linewidth=0.6)[0] for ax in axes]
    axes[-1].set_xlabel("Time (s)")

    s_ep = Slider(fig.add_axes([0.2, 0.03, 0.6, 0.03]), "Epoch", 1, n_epochs,
                  valinit=1, valstep=1)
    s_ch = Slider(fig.add_axes([0.9, 0.12, 0.03, 0.8]), "Page", 1, max(n_pages, 1),
                  valinit=max(n_pages, 1), valstep=1, orientation="vertical")

    def update(_=None):
        ep = int(s_ep.val) - 1
        t = times + ep * epoch_dur
        page = n_pages - int(s_ch.val)            # slider top = first channels
        start = page * n_visible_ch
        chans = range(start, min(start + n_visible_ch, n_channels))

        for i, ax in enumerate(axes):
            line = lines[i]
            if i < len(chans):
                y = data[ep, chans[i]]
                line.set_data(t, y)
                ax.set_ylabel(ch_names[chans[i]], fontsize=8, rotation=0, labelpad=20)
                lo, hi = y.min(), y.max()
                pad = 0.1 * (hi - lo) if hi > lo else 1.0
                ax.set_ylim(lo - pad, hi + pad)
            else:
                line.set_data(t, np.zeros_like(t))
                ax.set_ylabel("")
                ax.set_ylim(-1, 1)
        axes[-1].set_xlim(t[0], t[-1])
        fig.suptitle(f"{title} | Epoch {ep + 1}/{n_epochs} | "
                     f"{t[0]:.1f}-{t[-1]:.1f} s | Channels {start + 1}-{chans[-1] + 1}")
        fig.canvas.draw_idle()

    s_ep.on_changed(update)
    s_ch.on_changed(update)
    update()
    plt.show()
    return fig, (s_ep, s_ch)
