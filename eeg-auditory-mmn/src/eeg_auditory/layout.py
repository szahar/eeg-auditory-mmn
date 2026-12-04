"""Channel layout of the g.tec recordings (MATLAB ``y`` matrix).

Each recording is stored as a 2-D array ``y`` of shape ``(n_rows, n_samples)``
with the following row order::

    row 0                 time stamp
    rows 1 ...            active EEG electrodes
    ...                   reference electrodes (A1, A2)
    ...                   EOG
    ...                   ECG
    (``gap_before_stim`` unused rows, e.g. a sample counter)
    2 rows                stimulus channels:
                            stim[0] -> trigger codes (1 = standard, 2 = deviant)
                            stim[1] -> sound onset (audio detector, >= 1 when on)
"""

from __future__ import annotations

from dataclasses import dataclass

N_EEG_ACTIVE = 62
N_REF = 2
N_EOG = 2
N_ECG = 1


@dataclass(frozen=True)
class EEGLayout:
    """Row slices, channel names and channel types of one recording."""

    eeg: slice
    ref: slice
    eog: slice
    ecg: slice
    stim: slice
    names: tuple[str, ...]
    types: tuple[str, ...]

    @property
    def signal_rows(self) -> slice:
        """Rows holding EEG + reference + EOG + ECG (everything but stim)."""
        return slice(self.eeg.start, self.ecg.stop)

    @property
    def aux_names(self) -> list[str]:
        """Names of the EOG and ECG channels (in row order)."""
        n_aux = (self.eog.stop - self.eog.start) + (self.ecg.stop - self.ecg.start)
        return list(self.names[-n_aux:])

    @property
    def aux_types(self) -> list[str]:
        n_aux = len(self.aux_names)
        return list(self.types[-n_aux:])


def get_eeg_layout(
    num_active: int = N_EEG_ACTIVE,
    num_ref: int = N_REF,
    num_eog: int = N_EOG,
    num_ecg: int = N_ECG,
    first_row: int = 1,
    gap_before_stim: int = 1,
) -> EEGLayout:
    """Return the row layout of a g.tec ``y`` matrix.

    Parameters
    ----------
    num_active, num_ref, num_eog, num_ecg : int
        Number of channels of each kind.
    first_row : int
        Index of the first EEG row (row 0 holds the time stamps).
    gap_before_stim : int
        Number of unused rows between the ECG and the two stimulus rows.

    Returns
    -------
    EEGLayout
        ``names``/``types`` cover the signal channels only (no stim). The
        EEG names are placeholders: the real electrode labels come from the
        montage file (see :func:`eeg_auditory.io.load_channel_names`).
    """
    i = first_row
    eeg = slice(i, i + num_active)
    i += num_active
    ref = slice(i, i + num_ref)
    i += num_ref
    eog = slice(i, i + num_eog)
    i += num_eog
    ecg = slice(i, i + num_ecg)
    i += num_ecg + gap_before_stim
    stim = slice(i, i + 2)

    names = (
        [f"EEG{k + 1}" for k in range(num_active)]
        + [f"A{k + 1}" for k in range(num_ref)]
        + [f"EOG{k + 1}" for k in range(num_eog)]
        + [f"ECG{k + 1}" for k in range(num_ecg)]
    )
    types = ["eeg"] * (num_active + num_ref) + ["eog"] * num_eog + ["ecg"] * num_ecg

    return EEGLayout(eeg, ref, eog, ecg, stim, tuple(names), tuple(types))


def layout_for(info: dict) -> EEGLayout:
    """Layout of one block, using the channel counts stored in its info dict."""
    return get_eeg_layout(
        num_active=info.get("EEG_active", N_EEG_ACTIVE),
        num_ref=info.get("EEG_ref", N_REF),
        num_eog=info.get("EOG", N_EOG),
        num_ecg=info.get("ECG", N_ECG),
    )
