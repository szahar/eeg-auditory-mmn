"""Block-level preprocessing, ICA helpers and epoch bookkeeping."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import mne
import numpy as np
import pandas as pd

from .layout import EEGLayout

logger = logging.getLogger(__name__)

# g.tec .mat files store signals in microvolts; MNE expects volts.
MICROVOLT = 1e-6


def default_montage_name() -> str:
    """Standard 10-20 montage name (renamed ``colin27_1020`` in MNE 1.13, same positions)."""
    builtin = mne.channels.get_builtin_montages()
    return "colin27_1020" if "colin27_1020" in builtin else "standard_1020"


@dataclass
class PreprocessingParams:
    """Parameters of :func:`preprocess_block` (defaults = values used in the study)."""

    ref_channels: tuple[str, ...] = ("A1", "A2")
    eeg_band: tuple[float, float] = (0.1, 40.0)   # IIR Butterworth, order 3
    eog_band: tuple[float, float] = (1.0, 10.0)   # FIR
    ecg_highpass: float = 0.5                      # IIR Butterworth, order 5
    crop_margin_sec: float = 0.5                   # around first/last event
    fixed_epoch_sec: float = 20.0                  # epochs used for channel QC
    data_scale: float = MICROVOLT
    montage: str = field(default_factory=default_montage_name)
    max_delay_sec: float = 1.0
    extra: dict = field(default_factory=dict)


def build_raw(eeg_struct: dict, layout: EEGLayout, eeg_names: list[str],
              data_scale: float = MICROVOLT) -> mne.io.RawArray:
    """Create an MNE Raw object (EEG + reference + EOG + ECG) from a g.tec struct."""
    data = np.asarray(eeg_struct["y"][layout.signal_rows, :], dtype=float) * data_scale
    ch_names = list(eeg_names) + layout.aux_names
    ch_types = list(layout.types)
    if len(ch_names) != data.shape[0]:
        raise ValueError(
            f"{len(ch_names)} channel names but {data.shape[0]} data rows; "
            "check the montage file and the layout channel counts."
        )
    info = mne.create_info(ch_names, sfreq=float(eeg_struct["SR"]), ch_types=ch_types)
    return mne.io.RawArray(data, info, verbose=False)


def _filter_inplace(raw: mne.io.BaseRaw, picks, **kwargs) -> None:
    if len(picks) == 0:
        return
    raw._data[picks] = mne.filter.filter_data(
        raw.get_data(picks=picks), sfreq=raw.info["sfreq"], verbose=False, **kwargs
    )


def preprocess_block(
    raw: mne.io.BaseRaw,
    annot: mne.Annotations | None,
    params: PreprocessingParams,
) -> tuple[mne.io.RawArray, mne.Epochs]:
    """Reference, crop, filter and cut one block into fixed-length epochs.

    Steps
    -----
    1. Re-reference EEG to the mean of ``params.ref_channels`` (linked mastoids).
    2. Attach annotations and crop to ``[first event - margin, last event + margin]``.
    3. Filter EEG (IIR band-pass), EOG (FIR band-pass) and ECG (IIR high-pass).
    4. Set the montage and create fixed-length epochs (for channel QC).
    """
    raw, _ = mne.set_eeg_reference(raw, ref_channels=list(params.ref_channels),
                                   copy=True, verbose=False)

    annot = annot if annot is not None else mne.Annotations([], [], [])
    if len(annot):
        tmin = max(0.0, annot.onset[0] - params.crop_margin_sec)
        tmax = min(raw.times[-1], annot.onset[-1] + params.crop_margin_sec)
    else:
        tmin, tmax = 0.0, raw.times[-1]

    raw.set_annotations(annot)
    raw.crop(tmin=tmin, tmax=tmax)

    # Re-create the object so that the first sample is 0 (simplifies concatenation)
    ann = raw.annotations
    clean = mne.io.RawArray(raw.get_data(), raw.info.copy(), verbose=False)
    clean.set_annotations(mne.Annotations(
        onset=ann.onset - raw.first_samp / raw.info["sfreq"],
        duration=ann.duration,
        description=ann.description,
    ))

    l_eeg, h_eeg = params.eeg_band
    _filter_inplace(clean, mne.pick_types(clean.info, eeg=True),
                    l_freq=l_eeg, h_freq=h_eeg, method="iir",
                    iir_params=dict(order=3, ftype="butter"))
    _filter_inplace(clean, mne.pick_types(clean.info, eeg=False, eog=True),
                    l_freq=params.eog_band[0], h_freq=params.eog_band[1],
                    phase="zero-double", fir_window="hann", fir_design="firwin2")
    _filter_inplace(clean, mne.pick_types(clean.info, eeg=False, ecg=True),
                    l_freq=params.ecg_highpass, h_freq=None, method="iir",
                    iir_params=dict(order=5, ftype="butter"))

    clean.set_montage(params.montage, on_missing="warn")

    epochs = mne.make_fixed_length_epochs(clean, duration=params.fixed_epoch_sec,
                                          preload=True, verbose=False)
    return clean, epochs


def concatenate_blocks(blocks: dict) -> tuple[mne.io.BaseRaw, mne.Epochs, list]:
    """Concatenate the preprocessed blocks of one subject (in block order).

    Returns the concatenated raw, the concatenated QC epochs, and the list of
    block numbers in concatenation order (needed by :func:`split_epochs_by_block`).
    """
    order = sorted(b for b in blocks if isinstance(b, (int, np.integer)))
    if not order:
        raise ValueError("No preprocessed blocks to concatenate.")
    raws = [blocks[b]["raw_filt"].copy() for b in order]
    epochs = mne.concatenate_epochs([blocks[b]["epochs_filt"] for b in order], verbose=False)
    return mne.concatenate_raws(raws, verbose=False), epochs, order


def pick_active_eeg(inst, ref_channels=("A1", "A2")):
    """Copy of ``inst`` with only the active EEG electrodes (reference electrodes dropped)."""
    out = inst.copy().pick("eeg", exclude=[])
    drop = [ch for ch in ref_channels if ch in out.ch_names]
    return out.drop_channels(drop)


# =============================================================================
# ICA
# =============================================================================
ARTIFACT_LABELS = frozenset({
    "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise",
})


def fit_ica(raw: mne.io.BaseRaw, highpass: float = 1.0, n_components=None,
            method: str = "infomax", random_state: int = 1):
    """Fit extended-Infomax ICA on a high-passed copy of ``raw``.

    Returns the fitted ICA and the high-passed copy (needed for ICLabel and
    for plotting). ``raw`` itself is not modified.
    """
    from mne.preprocessing import ICA

    raw_hp = raw.copy().filter(l_freq=highpass, h_freq=None, fir_design="firwin",
                               verbose=False)
    fit_params = {"extended": True} if method in ("infomax", "picard") else None
    ica = ICA(n_components=n_components, method=method, random_state=random_state,
              max_iter="auto", fit_params=fit_params)
    ica.fit(raw_hp)
    return ica, raw_hp


def label_ica_components(ica, raw_hp, threshold: float = 0.75,
                         artifact_labels=ARTIFACT_LABELS) -> pd.DataFrame:
    """Classify components with ICLabel and flag artifact candidates.

    Returns a table with columns ``label``, ``proba`` and ``decision``
    (``"exclude"``, ``"review"`` or ``""``).
    """
    from mne_icalabel import label_components

    res = label_components(raw_hp, ica, method="iclabel")
    df = pd.DataFrame({"label": res["labels"], "proba": res["y_pred_proba"]})
    is_art = df["label"].isin(artifact_labels)
    df["decision"] = np.where(is_art & (df["proba"] > threshold), "exclude",
                              np.where(is_art, "review", ""))
    df.index.name = "IC"
    return df


# =============================================================================
# Epoch bookkeeping
# =============================================================================
def rejection_report(epochs_auto: mne.Epochs, n_rejected_manual: int) -> dict:
    """Print and return counts of automatically and manually rejected epochs."""
    n_total = len(epochs_auto.drop_log)
    n_auto_kept = len(epochs_auto)
    n_auto = n_total - n_auto_kept
    n_final = n_auto_kept - n_rejected_manual

    counts = Counter()
    for reasons in epochs_auto.drop_log:
        for reason in set(reasons):
            if reason in epochs_auto.ch_names:
                counts[reason] += 1
    by_channel = (
        pd.DataFrame(counts.items(), columns=["channel", "rejected_epochs"])
        .sort_values("rejected_epochs", ascending=False, ignore_index=True)
    )
    if n_auto:
        by_channel["pct_of_auto_rejected"] = 100 * by_channel["rejected_epochs"] / n_auto

    def pct(n):
        return 100 * n / n_total if n_total else float("nan")

    print(f"Initial epochs           : {n_total}")
    print(f"Automatic rejection      : {n_auto:5d} ({pct(n_auto):.2f}% of initial)")
    print(f"Manual rejection         : {n_rejected_manual:5d} ({pct(n_rejected_manual):.2f}% of initial)")
    print(f"Total rejected           : {n_auto + n_rejected_manual:5d} "
          f"({pct(n_auto + n_rejected_manual):.2f}% of initial)")
    print(f"Remaining epochs         : {n_final}")
    if len(by_channel):
        print("\nChannels responsible for automatic rejection:")
        print(by_channel.to_string(index=False))

    return {"n_total": n_total, "n_auto": n_auto, "n_manual": n_rejected_manual,
            "n_final": n_final, "by_channel": by_channel}


def split_epochs_by_block(epochs: mne.Epochs, block_order: list) -> dict:
    """Split concatenated epochs back into blocks using the ``EDGE boundary`` annotations.

    ``block_order`` is the list returned by :func:`concatenate_blocks`, so
    keys are the *real* block numbers even when some blocks were skipped.
    """
    sfreq = epochs.info["sfreq"]
    ann = epochs.annotations
    edges = np.sort(ann.onset[ann.description == "EDGE boundary"])
    # Concatenated raws start at sample 0 (see preprocess_block), so annotation
    # times and event samples share the same origin.
    edge_samples = np.round(edges * sfreq).astype(int)
    if len(edge_samples) + 1 != len(block_order):
        raise ValueError(
            f"{len(edge_samples) + 1} segments found but {len(block_order)} blocks expected."
        )
    segment = np.searchsorted(edge_samples, epochs.events[:, 0], side="right")
    out = {}
    for seg_idx, block in enumerate(block_order):
        idx = np.flatnonzero(segment == seg_idx)
        if idx.size:
            out[block] = epochs[idx]
    return out


def balance_conditions(epochs: mne.Epochs, cond_a: str, cond_b: str,
                       rng: np.random.Generator) -> tuple[mne.Epochs, mne.Epochs]:
    """Randomly subsample the larger condition so both have the same number of epochs."""
    a, b = epochs[cond_a], epochs[cond_b]
    n = min(len(a), len(b))
    if len(a) > n:
        a = a[np.sort(rng.choice(len(a), size=n, replace=False))]
    if len(b) > n:
        b = b[np.sort(rng.choice(len(b), size=n, replace=False))]
    return a, b
