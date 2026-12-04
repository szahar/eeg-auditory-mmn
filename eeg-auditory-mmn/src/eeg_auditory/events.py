"""Trigger / sound-onset extraction and repair of missing sound onsets.

The stimulus PC sends a trigger (``stim[0]``: 1 = standard, 2 = deviant) and
an audio detector marks the actual sound onset (``stim[1]``). The sound onset
is the physiologically relevant time-locking event, but the audio detector
occasionally misses a sound. Missing onsets are reconstructed as
``trigger + mean trigger-to-sound delay``, where the mean delay is estimated
from *other* blocks (same subject) or *other* subjects.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import mne
import numpy as np

from .layout import EEGLayout

logger = logging.getLogger(__name__)

STANDARD, DEVIANT = 1, 2


# =============================================================================
# Onset detection
# =============================================================================
def get_onsets(x) -> np.ndarray:
    """Return the index of the first sample of each contiguous non-zero run."""
    x = np.asarray(x).ravel()
    idx = np.flatnonzero(x)
    if idx.size == 0:
        return np.array([], dtype=int)
    return idx[np.insert(np.diff(idx) > 1, 0, True)]


def extract_trigger_events(stim) -> tuple[np.ndarray, np.ndarray]:
    """Return chronologically sorted trigger samples and labels from ``stim[0]``."""
    codes = np.asarray(stim[0]).ravel()
    samples, labels = [], []
    for code in (STANDARD, DEVIANT):
        onsets = get_onsets(codes == code)
        samples.append(onsets)
        labels.append(np.full(onsets.size, code, dtype=int))
    samples = np.concatenate(samples)
    labels = np.concatenate(labels)
    order = np.argsort(samples, kind="stable")
    return samples[order].astype(int), labels[order].astype(int)


def extract_sound_onsets(stim) -> np.ndarray:
    """Return the samples at which the audio detector (``stim[1]``) switches on."""
    return get_onsets(np.asarray(stim[1]).ravel() >= 1)


# =============================================================================
# Delay estimation
# =============================================================================
def block_delays(stim, sfreq: float, max_delay_sec: float = 1.0) -> np.ndarray | None:
    """Plausible trigger-to-sound delays (s) of one block, or ``None``.

    A block is only used as a reference if its trigger and sound-onset counts
    match (so that events can be paired one-to-one). Only delays in
    ``[0, max_delay_sec]`` are returned.
    """
    triggers, _ = extract_trigger_events(stim)
    sounds = extract_sound_onsets(stim)
    if triggers.size == 0 or triggers.size != sounds.size:
        return None
    delays = (sounds - triggers) / float(sfreq)
    delays = delays[(delays >= 0) & (delays <= max_delay_sec)]
    return delays if delays.size else None


def pooled_mean_delay(blocks, get_layout, max_delay_sec: float = 1.0, tag: str = "REFERENCE"):
    """Mean trigger-to-sound delay pooled over ``(subject, block, info)`` items.

    Only auditory blocks with matching trigger / sound counts contribute.
    ``blocks`` may be a generator (e.g. one that loads files lazily).
    Returns ``(mean_delay_sec or None, n_events)``.
    """
    pooled = []
    for subj, block, info in blocks:
        eeg = info.get("eeg_data")
        if eeg is None or info.get("condition") != "Auditory":
            continue
        layout = get_layout(info)
        delays = block_delays(eeg["y"][layout.stim], float(eeg["SR"]), max_delay_sec)
        if delays is None:
            logger.info("[%s SKIP] Subject %s, Block %s", tag, subj, block)
            continue
        logger.info("[%s] Subject %s, Block %s: %d delays", tag, subj, block, delays.size)
        pooled.append(delays)

    if not pooled:
        logger.warning("[%s] no valid reference delays found.", tag)
        return None, 0
    pooled = np.concatenate(pooled)
    mean = float(pooled.mean())
    logger.info(
        "[%s SUMMARY] mean delay = %.2f ms, SD = %.2f ms, n = %d events",
        tag, mean * 1e3, pooled.std() * 1e3, pooled.size,
    )
    return mean, int(pooled.size)


def estimate_mean_delay_from_other_blocks(
    subject_files: dict,
    subject,
    current_block,
    get_layout: Callable[[dict], EEGLayout],
    max_delay_sec: float = 1.0,
) -> tuple[float | None, int]:
    """Mean trigger-to-sound delay pooled over the subject's *other* auditory blocks."""
    blocks = (
        (subject, b, info)
        for b, info in subject_files.get(subject, {}).items()
        if b != current_block
    )
    return pooled_mean_delay(blocks, get_layout, max_delay_sec, "BLOCK REFERENCE")


def estimate_mean_delay_from_other_subjects(
    subject_files: dict,
    exclude_subjects: Iterable,
    get_layout: Callable[[dict], EEGLayout],
    max_delay_sec: float = 1.0,
) -> tuple[float | None, int]:
    """Mean trigger-to-sound delay pooled over all subjects not in ``exclude_subjects``."""
    exclude = set(exclude_subjects)
    blocks = (
        (s, b, info)
        for s, s_blocks in subject_files.items()
        if s not in exclude
        for b, info in s_blocks.items()
    )
    return pooled_mean_delay(blocks, get_layout, max_delay_sec, "GROUP REFERENCE")


# =============================================================================
# Reconstruction of missing sound onsets
# =============================================================================
def reconstruct_sound_onsets(
    trigger_samples,
    trigger_labels,
    sound_onsets,
    sfreq: float,
    mean_delay_sec: float | None,
    max_delay_sec: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair every trigger with a sound onset, reconstructing missing ones.

    For each trigger the first observed sound onset within
    ``[trigger, min(next trigger, trigger + max_delay_sec)]`` is kept. If there
    is none, the onset is set to ``trigger + mean_delay_sec``.

    Returns
    -------
    onsets, labels : ndarray
        One sound onset (sample) and its trigger label per trigger.
    """
    trigger_samples = np.asarray(trigger_samples, dtype=int)
    trigger_labels = np.asarray(trigger_labels, dtype=int)
    sound_onsets = np.sort(np.asarray(sound_onsets, dtype=int))
    n_trig = trigger_samples.size

    if n_trig == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if sound_onsets.size > n_trig:
        raise ValueError(
            f"Found {sound_onsets.size} sound onsets but only {n_trig} triggers; "
            "extra sound events cannot be resolved automatically."
        )

    max_delay = int(round(max_delay_sec * sfreq))
    onsets = np.empty(n_trig, dtype=int)
    n_reconstructed = 0

    for i, trig in enumerate(trigger_samples):
        nxt = trigger_samples[i + 1] if i < n_trig - 1 else trig + max_delay + 1
        in_window = sound_onsets[
            (sound_onsets >= trig) & (sound_onsets < nxt) & (sound_onsets - trig <= max_delay)
        ]
        if in_window.size > 1:
            logger.warning("Trigger %d has %d candidate sound onsets; keeping the first.",
                           i + 1, in_window.size)
        if in_window.size:
            onsets[i] = in_window[0]
            continue

        if mean_delay_sec is None:
            raise RuntimeError(
                "A sound onset is missing but no mean trigger-to-sound delay is available."
            )
        rec = int(round(trig + mean_delay_sec * sfreq))
        if not (0 <= rec - trig <= max_delay):
            raise RuntimeError(f"Reconstructed onset for trigger {i + 1} is implausible.")
        if i < n_trig - 1 and rec >= nxt:
            raise RuntimeError(f"Reconstructed onset for trigger {i + 1} overlaps the next trigger.")
        onsets[i] = rec
        n_reconstructed += 1
        logger.info("[CORRECTION] trigger %d/%d: sound onset reconstructed at %.6f s",
                    i + 1, n_trig, rec / sfreq)

    if n_reconstructed:
        logger.warning("%d of %d sound onsets were reconstructed.", n_reconstructed, n_trig)

    order = np.argsort(onsets, kind="stable")
    return onsets[order], trigger_labels[order]


def repair_missing_sound_onsets(
    trigger_samples,
    trigger_labels,
    sound_onsets,
    sfreq: float,
    max_delay_sec: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`reconstruct_sound_onsets`, but the delay is the *within-block* median.

    Use this when no other block/subject is available as reference. Nothing is
    changed when trigger and sound counts already match.
    """
    trigger_samples = np.asarray(trigger_samples, dtype=int)
    trigger_labels = np.asarray(trigger_labels, dtype=int)
    sound_onsets = np.sort(np.asarray(sound_onsets, dtype=int))

    if trigger_samples.size == sound_onsets.size:
        return sound_onsets, trigger_labels

    max_delay = int(round(max_delay_sec * sfreq))
    delays = []
    for i, trig in enumerate(trigger_samples):
        nxt = trigger_samples[i + 1] if i < trigger_samples.size - 1 else trig + max_delay + 1
        win = sound_onsets[(sound_onsets > trig) & (sound_onsets < nxt)
                           & (sound_onsets - trig <= max_delay)]
        if win.size == 1:
            delays.append(win[0] - trig)
    if not delays:
        raise RuntimeError("No valid trigger/sound pairs to estimate the delay from.")

    median_delay_sec = float(np.median(delays)) / sfreq
    return reconstruct_sound_onsets(trigger_samples, trigger_labels, sound_onsets,
                                    sfreq, median_delay_sec, max_delay_sec)


# =============================================================================
# Annotations
# =============================================================================
ANNOT_DURATION_SEC = 0.1   # duration given to each sound event
ANNOT_DROP_FIRST = 1       # number of events discarded at the start of each block


def create_block_annotations(
    stim,
    sfreq: float,
    label: str = "",
    reference_delay=None,
    max_delay_sec: float = 1.0,
    duration_sec: float = ANNOT_DURATION_SEC,
    n_drop_first: int = ANNOT_DROP_FIRST,
) -> mne.Annotations:
    """Build the auditory events of one block from its stimulus channels.

    * Events are placed at the **sound onsets** (``stim[1]``) and labelled with
      the trigger code (``stim[0]``: ``'1'`` standard, ``'2'`` deviant).
    * If trigger and sound counts differ, missing sound onsets are
      reconstructed as ``trigger + reference delay``. ``reference_delay`` is
      the mean delay (s) from other blocks / subjects, or a zero-argument
      callable returning it (evaluated only when a correction is needed).
      If no reference delay is available, the within-block median delay is used
      (:func:`repair_missing_sound_onsets`).
    * The first ``n_drop_first`` events of the block are discarded.

    Onsets are in seconds from the first sample of the recording.
    """
    triggers, trig_labels = extract_trigger_events(stim)
    sounds = extract_sound_onsets(stim)
    logger.info("[INFO] %s: %d triggers, %d sound onsets.", label, triggers.size, sounds.size)

    if sounds.size == triggers.size:
        onsets, labels = sounds, trig_labels.copy()
        logger.info("[INFO] %s: trigger and sound-onset counts match.", label)
    else:
        delay = reference_delay() if callable(reference_delay) else reference_delay
        if delay is not None:
            logger.info("[CORRECTION] %s: reconstructing missing sound onsets with a "
                        "reference delay of %.2f ms.", label, delay * 1e3)
            onsets, labels = reconstruct_sound_onsets(
                triggers, trig_labels, sounds, sfreq, delay, max_delay_sec)
        else:
            logger.warning("[WARNING] %s: no reference delay available; using the "
                           "within-block median delay.", label)
            onsets, labels = repair_missing_sound_onsets(
                triggers, trig_labels, sounds, sfreq, max_delay_sec)

    if onsets.size != labels.size:
        raise RuntimeError(f"{label}: {onsets.size} sound onsets but {labels.size} labels.")

    onsets, labels = onsets[n_drop_first:], labels[n_drop_first:]
    return mne.Annotations(
        onset=np.asarray(onsets, dtype=float) / float(sfreq),
        duration=np.full(onsets.size, float(duration_sec)),
        description=np.asarray(labels).astype(str),
    )

def make_sound_annotations(
    stim,
    sfreq: float,
    mean_delay_sec: float | None,
    max_delay_sec: float = 1.0,
) -> mne.Annotations:
    """Build MNE annotations (``'1'`` standard, ``'2'`` deviant) at the sound onsets."""
    triggers, labels = extract_trigger_events(stim)
    sounds = extract_sound_onsets(stim)
    onsets, labels = reconstruct_sound_onsets(
        triggers, labels, sounds, sfreq, mean_delay_sec, max_delay_sec
    )
    return mne.Annotations(
        onset=onsets / float(sfreq),
        duration=np.zeros(onsets.size),
        description=labels.astype(str),
    )


def load_annotations_mat(path: str | Path) -> mne.Annotations:
    """Load annotations saved as a .mat file with ``onset_sec``, ``duration``, ``description``."""
    from scipy.io import loadmat

    mat = loadmat(path)
    onset = np.atleast_1d(mat["onset_sec"].squeeze()).astype(float)
    duration = np.atleast_1d(mat["duration"].squeeze()).astype(float)
    desc = mat["description"]
    if desc.dtype == object:                      # MATLAB cell array of strings
        desc = [str(np.asarray(d).squeeze()) for d in desc.ravel()]
    else:                                         # char matrix, one row per event
        desc = list(np.atleast_1d(desc))
    desc = [d.strip() for d in desc]
    if not (len(onset) == len(duration) == len(desc)):
        raise ValueError(f"{path}: onset/duration/description lengths differ.")
    return mne.Annotations(onset=onset, duration=duration, description=desc)


def save_annotations_mat(annot: mne.Annotations, path: str | Path) -> None:
    """Save annotations in the .mat format read by :func:`load_annotations_mat`."""
    from scipy.io import savemat

    savemat(path, {
        "onset_sec": np.asarray(annot.onset),
        "duration": np.asarray(annot.duration),
        "description": np.array([str(d) for d in annot.description], dtype="U"),
    })
