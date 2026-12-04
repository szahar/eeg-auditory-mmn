"""Configuration shared by all pipeline scripts. Edit this file for your setup.

Paths can also be given as environment variables (``EEG_DATA_ROOT``,
``EEG_OUTPUT_ROOT``, ``EEG_MONTAGE_FILE``), so this file needs no edits when
the code runs on another machine.
"""

import os
from pathlib import Path

from eeg_auditory.preprocessing import PreprocessingParams

# ============================================================================ paths
DATASET = "SND"                                   # "ISI", "ROI" or "SND" (or --dataset)
DATA_ROOT = Path(os.environ.get("EEG_DATA_ROOT", "/path/to/EEG fNIRS auditory/Data"))
OUTPUT_ROOT = Path(os.environ.get("EEG_OUTPUT_ROOT", "/path/to/Processed data"))
MONTAGE_FILE = Path(os.environ.get("EEG_MONTAGE_FILE", "/path/to/gtec_gamma_64chans.mat"))

DATASET_DIRS = {"ISI": "Pilot ISI", "ROI": "Pilot ROI", "SND": "Pilot SND"}


def dataset_paths(dataset: str = DATASET) -> dict:
    """Input, annotation and output folders of a dataset."""
    base = DATA_ROOT / DATASET_DIRS[dataset] / "Auditory"
    return {
        "input_root": base / "Raw",
        "annot_root": base / "annotations",
        "out_dir": OUTPUT_ROOT / f"Pilot {dataset}" / "Evoked" / "EEG",
    }


# ============================================================================ 01_preprocess.py
# Auditory events: recordings without a "SubjectXX_BlockYY_" prefix get their
# events created and saved to annotations/, then the raw file is renamed.
# Renamed recordings load their saved events.
RENAME_FILES = True                   # False (or --no-rename): never rename raw files
SUBJECTS_USE_GROUP_DELAY = (1, 2)     # reference delay = mean of all OTHER subjects
                                      # (everyone else: mean of the subject's other blocks)
ANNOT_DURATION_SEC = 0.1              # duration of each sound event
ANNOT_DROP_FIRST = 1                  # events discarded at the start of each block

PARAMS = PreprocessingParams()        # reference, filters, crop margin, units

# ============================================================================ 02_clean.py
CHANNEL_METRICS = ["maxabs", "var", "zvalue"]
EPOCH_METRICS = ["var", "zvalue"]
ICA_HIGHPASS = 1.0                    # Hz, for fitting ICA only
ICA_N_COMPONENTS = None               # None = all (rank of the data)
ICLABEL_THRESHOLD = 0.75              # artifact probability for pre-selecting a component
EPOCH_TMIN, EPOCH_TMAX = -0.1, 0.5    # s, around the sound onset
REJECT = dict(eeg=100e-6)             # V (100 µV peak-to-peak)
BASELINE = None                       # e.g. (None, 0) for pre-stimulus baseline correction

# ============================================================================ 03_erp_mmn.py
# Condition of each AUDITORY block, in recording order, per subject.
# Subjects missing from the map (or datasets with an empty map) are analysed as
# a single condition "all" using SELECT_BLOCKS.
BLOCK_CONDITIONS = {
    "SND": {   # P / M sounds
        1: ["P", "M", "P", "M"],   2: ["M", "P", "M", "P"],   3: ["P", "M", "P", "M"],
        4: ["M", "P", "P", "M"],   5: ["P", "M", "M", "P"],   6: ["M", "M", "P", "P"],
        7: ["P", "P", "M", "M"],   8: ["M", "P", "M", "P"],   9: ["P", "M", "M", "P"],
        10: ["M", "P", "P", "M"],  11: ["M", "M", "P", "P"],  12: ["P", "P", "M", "M"],
        13: ["M", "P", "M", "P"],  14: ["P", "M", "P", "M"],  15: ["P", "M", "P", "M"],
        16: ["M", "P", "P", "M"],
    },
    "ROI": {   # fNIRS target region
        2: ["MTG", "MTG", "MFG", "MFG"],  3: ["MTG", "MTG", "MFG", "MFG"],
        4: ["MFG", "MFG", "MTG", "MTG"],  5: ["MFG", "MFG", "MTG", "MTG"],
        6: ["MFG", "MFG", "MTG", "MTG"],
    },
    "ISI": {},  # fill in, e.g. {1: ["2s", "3s", "2s", "3s"], ...}
}
SELECT_BLOCKS = [2, 4]                # used when a subject has no condition map
BALANCE_TRIALS = True                 # MMN from equal numbers of standards and deviants
RANDOM_SEED = 42                      # trial-count balancing
MMN_WINDOW = (0.10, 0.30)             # s, window for MMN peak search

# ============================================================================ 04_group.py
# Contrast between conditions: MMN(first) - MMN(second)
CONDITION_CONTRAST = {"SND": ("P", "M"), "ROI": ("MFG", "MTG"), "ISI": ("3s", "2s")}
EXCLUDE_SUBJECTS = {"SND": [], "ROI": [], "ISI": []}   # subject numbers (not indices!)

ROI_CHANNELS = ["F1", "Fz", "F2", "FC1", "FCz", "FC2", "C1", "Cz", "C2", "CP1", "CPz", "CP2"]
PEAK_CHANNELS = ["Fz", "FCz", "Cz"]   # per-subject MMN peak on the average of these
CLUSTER_WINDOW = (0.10, 0.30)         # s, time window of the cluster tests
N_PERMUTATIONS = 4096
ALPHA = 0.05
PEAK_SEARCH = (0.05, 0.30)            # s, grand-average peak search (mean-amplitude tests)
PEAK_HALF_WIDTH = 0.020               # s, ± around the peak
TOPO_TIMES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
