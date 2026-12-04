# EEG auditory oddball: preprocessing and MMN analysis

Python pipeline for preprocessing 64-channel **g.tec** EEG recorded during an
auditory oddball paradigm and computing the **mismatch negativity (MMN)**.
It is built on [MNE-Python](https://mne.tools) and has interactive steps for
quality control: an epoch browser, browser-based apps for selecting bad
channels and epochs, and ICA with ICLabel. Everything runs as plain Python
scripts.

## Pipeline

```
raw .mat (g.tec, MATLAB v7.3)
  └─ auditory events (first opening only, then loaded from disk)
       ├─ events at sound onsets, labelled with the trigger code
       ├─ missing sound onsets = trigger + mean trigger→sound delay (other subjects / other blocks)
       └─ first event of each block discarded; saved, then raw file renamed SubjectXX_BlockYY_…
  └─ per block
       ├─ re-reference to linked mastoids (A1, A2)
       ├─ crop to first/last event ± 0.5 s
       ├─ filter: EEG 0.1–40 Hz (Butterworth IIR, order 3) · EOG 1–10 Hz (FIR) · ECG > 0.5 Hz
       └─ 20 s fixed-length epochs (for quality control)
  └─ concatenate blocks per subject
  └─ quality control (per subject, interactive)
       ├─ visual inspection
       ├─ bad-channel selection (maxabs / var / z-value) → interpolation
       ├─ ICA (extended Infomax, fitted on a 1 Hz high-passed copy) + ICLabel
       ├─ event epochs −100…500 ms, rejection > 100 µV
       └─ manual bad-epoch selection
  └─ subject level: average reference, epochs split into blocks, blocks grouped by condition
       └─ per condition: ERPs, MMN = deviant − standard (balanced trial counts), MMN peak
  └─ group level
       ├─ grand averages, global field power, fronto-central ROI waveforms (mean ± SEM)
       ├─ cluster permutation tests: MMN vs 0 per condition, condition contrast, pooled MMN
       │    (+ time extent, channels, Cohen's d_z / Hedges' g per cluster)
       ├─ mean-amplitude tests around each ROI channel's MMN peak (FDR)
       └─ point-by-point paired t-tests (FDR), per-subject MMN peaks, rejection summary
```

## Repository layout

```
├── scripts/
│   ├── config.py           # all settings: paths, filters, ICA, epochs, analysis
│   ├── 01_preprocess.py    # load, create/load events, preprocess, concatenate (batch)
│   ├── 02_clean.py         # interactive cleaning of one subject
│   ├── 03_erp_mmn.py       # subject ERPs and MMN per condition (batch)
│   └── 04_group.py         # group statistics and figures (batch)
├── src/eeg_auditory/       # the library used by the scripts
│   ├── io.py               # discover and load recordings, events on first opening
│   ├── layout.py           # row layout of the g.tec data matrix
│   ├── events.py           # trigger / sound-onset extraction, onset repair
│   ├── preprocessing.py    # per-block preprocessing, ICA helpers, epoch bookkeeping
│   ├── metrics.py          # channel / epoch summary metrics
│   ├── cleaning_app.py     # browser app for selecting bad channels and epochs
│   ├── viewers.py          # matplotlib epoch browser
│   ├── group.py            # group statistics (cluster tests, t-tests, effect sizes)
│   ├── plotting.py         # waveform, cluster and topography figures
│   └── paths.py            # output file names
└── tests/                  # pytest suite (runs on synthetic data)
```

## Installation

Requires Python ≥ 3.10. The `gui` extra installs Qt so that the plot windows
of `02_clean.py` are interactive; leave it out on a server that only runs
steps 1 and 3.

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gui]"
```

## Data

The raw data are not part of this repository. The scripts expect:

```
<EEG_DATA_ROOT>/Pilot <ISI|ROI|SND>/Auditory/
    Raw/Subject<N>/*EEG*_<AudioStimulation|RestingState>_*_DD_MM_YYYY_hh_mm_ss.mat
    annotations/SubjectXX_BlockYY_annotations.mat     # created by the pipeline
```

* **Recordings:** MATLAB v7.3 files with the data matrix `y` (row 0 = time,
  then 62 EEG, 2 reference, 2 EOG, 1 ECG, one unused row, trigger row, sound
  row) and the sampling rate `SR`. Signals are in µV. See `layout.py`.
* **Electrode labels:** `gtec_gamma_64chans.mat` (FieldTrip variable `channames`).
* **Auditory events:** the first time a recording is opened (its file name has
  no `SubjectXX_BlockYY_` prefix yet), the events are built from the stimulus
  channels and saved to `annotations/SubjectXX_BlockYY_annotations.mat`
  (`onset_sec`, `duration`, `description`: `'1'` standard, `'2'` deviant).
  The raw file is then renamed with the prefix. Later runs load the saved
  events. To recreate the events of a block, delete its annotation file and
  remove the prefix from the raw file name. Set `RENAME_FILES = False` for test
  runs that must not rename anything.

Set the paths in `scripts/config.py` or as environment variables:

```bash
export EEG_DATA_ROOT="/path/to/Data"
export EEG_OUTPUT_ROOT="/path/to/Processed data"
export EEG_MONTAGE_FILE="/path/to/gtec_gamma_64chans.mat"
```

## Usage

All settings are in `scripts/config.py`. Run the scripts from the repository
root, in this order:

```bash
# 1. All subjects, no interaction. Subjects already done are skipped (--overwrite to redo).
python scripts/01_preprocess.py
python scripts/01_preprocess.py --subjects 2 15

# 2. One subject at a time, interactive.
python scripts/02_clean.py --subject 2

# 3. Subject ERPs and MMN per condition (default: all cleaned subjects).
python scripts/03_erp_mmn.py

# 4. Group analysis.
python scripts/04_group.py
python scripts/04_group.py --exclude 3 4 --export-csv
```

Each script accepts `--dataset ISI|ROI|SND` and `--help`.

**Interactive cleaning (`02_clean.py`)** has three stages:

1. **Bad channels:** an epoch browser opens; close it to continue. The
   selection app then opens in your web browser. Click or box-select points to
   toggle them, click **Confirm selection**, then **Finalize dataset** twice.
   The script continues automatically.
2. **ICA:** ICLabel artifact components (probability > 0.75) are pre-selected.
   Click components in the plots to change the selection, close the source
   browser, then confirm the list in the terminal (press Enter, or type
   component numbers).
3. **Bad epochs:** amplitude rejection (> 100 µV), then the same browser app
   for removing epochs by hand.

Each stage saves its result. If you stop the script, the next run reuses the
finished stages. `--redo channels|ica|epochs|all` re-runs a stage and all
stages after it.

**Conditions.** `BLOCK_CONDITIONS` in `config.py` gives the condition of each
auditory block, in recording order, per subject (for SND: P / M; for ROI:
MFG / MTG). `CONDITION_CONTRAST` sets the group comparison (MMN of the first
condition minus the second). Subjects without a map are analysed as one
condition, `all`, using `SELECT_BLOCKS`. Subjects to leave out of the group
analysis go in `EXCLUDE_SUBJECTS`, as **subject numbers**.

**Outputs** (in `<EEG_OUTPUT_ROOT>/Pilot <X>/Evoked/EEG/sub-XX/`):

| File | Written by |
|---|---|
| `sub-XX_preproc_raw.fif`, `sub-XX_qc-epo.fif`, `sub-XX_blocks.json` | `01_preprocess.py` |
| `sub-XX_bad_channels.json`, `sub-XX_ica.fif`, `sub-XX_ic_labels.csv`, `sub-XX_cleaned_raw.fif`, `sub-XX_auto-epo.fif`, `sub-XX_cleaned-epo.fif`, `sub-XX_rejection.json` | `02_clean.py` |
| `sub-XX_<condition>-ave.fif` (standard, deviant, standard_bal, deviant_bal, mmn), `figures/*.png` | `03_erp_mmn.py` |

`03_erp_mmn.py` also keeps one row per subject and condition in `mmn_peaks.csv`.
`04_group.py` writes to `group/`: grand averages, `cluster_results.csv`,
`peak_window_tests.csv`, `pointwise_ttests.csv`, `subject_peaks.csv`,
`rejection_summary.csv`, `settings.json` (subjects and parameters of the run),
`figures/`, and with `--export-csv` long-format tables in `long/` (e.g. for R).

The library can also be used in your own code:

```python
from eeg_auditory import run_app, create_block_annotations
from eeg_auditory.preprocessing import PreprocessingParams, preprocess_block
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests run on synthetic data and cover event handling, metrics, the layout,
the cleaning-app logic and a full block → epochs pipeline.

## Citation

If you use this code, please cite the associated publication (add reference).

## License

MIT, see [LICENSE](LICENSE).
