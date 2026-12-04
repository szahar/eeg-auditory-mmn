"""EEG auditory oddball (MMN) preprocessing and analysis tools."""

from .cleaning_app import run_app
from .events import (
    create_block_annotations,
    estimate_mean_delay_from_other_blocks,
    estimate_mean_delay_from_other_subjects,
    extract_sound_onsets,
    extract_trigger_events,
    get_onsets,
    make_sound_annotations,
    reconstruct_sound_onsets,
    repair_missing_sound_onsets,
)
from .layout import EEGLayout, get_eeg_layout, layout_for
from .metrics import METRICS, compute_metric, compute_metrics

__version__ = "0.1.0"

__all__ = [
    "EEGLayout",
    "METRICS",
    "compute_metric",
    "compute_metrics",
    "create_block_annotations",
    "estimate_mean_delay_from_other_blocks",
    "estimate_mean_delay_from_other_subjects",
    "extract_sound_onsets",
    "extract_trigger_events",
    "get_eeg_layout",
    "get_onsets",
    "layout_for",
    "make_sound_annotations",
    "reconstruct_sound_onsets",
    "repair_missing_sound_onsets",
    "run_app",
]
