"""Discovery and loading of the raw g.tec recordings.

Expected folder structure::

    <input_root>/
        Subject1/
            ..._EEG_..._AudioStimulation_..._DD_MM_YYYY_hh_mm_ss.mat
            ..._EEG_..._RestingState_..._DD_MM_YYYY_hh_mm_ss.mat
        Subject2/
        ...

Blocks are numbered per subject in chronological order of the EEG files.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .events import (
    ANNOT_DROP_FIRST,
    ANNOT_DURATION_SEC,
    create_block_annotations,
    estimate_mean_delay_from_other_blocks,
    load_annotations_mat,
    pooled_mean_delay,
    save_annotations_mat,
)
from .layout import N_ECG, N_EEG_ACTIVE, N_EOG, N_REF, layout_for

logger = logging.getLogger(__name__)

_DT_PATTERN = re.compile(r"\d{2}_\d{2}_\d{4}_\d{2}_\d{2}_\d{2}")
_SUBJECT_PATTERN = re.compile(r"Subject(\d+)")
_PREFIX_PATTERN = re.compile(r"^Subject\d+_Block\d+_")


def block_prefix(subject: int, block: int) -> str:
    return f"Subject{subject:02d}_Block{block:02d}_"


def is_renamed(path: str | Path) -> bool:
    """True if the file already carries a ``SubjectXX_BlockYY_`` prefix (i.e. was processed)."""
    return bool(_PREFIX_PATTERN.match(Path(path).name))


def annotation_path(annot_root: str | Path, subject: int, block: int) -> Path:
    return Path(annot_root) / f"{block_prefix(subject, block)}annotations.mat"


def discover_recordings(input_root: str | Path) -> list[dict]:
    """List all time-stamped files in ``Subject<N>`` folders, sorted by subject and time.

    EEG files receive a ``"block"`` number (1, 2, ... per subject, chronological).
    """
    input_root = Path(input_root)
    records = []

    for folder in input_root.iterdir():
        m = _SUBJECT_PATTERN.fullmatch(folder.name)
        if not (folder.is_dir() and m):
            continue
        subject = int(m.group(1))

        for f in folder.iterdir():
            if not f.is_file():
                continue
            dt_match = _DT_PATTERN.search(f.stem)
            if not dt_match:
                continue
            day, month, year, hh, mm, ss = map(int, dt_match.group().split("_"))
            dt = datetime(year, month, day, hh, mm, ss)
            records.append({
                "file": f,
                "name": f.name.lower(),
                "datetime": dt,
                "date": dt.strftime("%Y-%m-%d"),
                "time": dt.strftime("%H:%M:%S"),
                "subject": subject,
            })

    records.sort(key=lambda r: (r["subject"], r["datetime"]))

    per_subject = defaultdict(int)
    for r in records:
        if "eeg" in r["name"]:
            per_subject[r["subject"]] += 1
            r["block"] = per_subject[r["subject"]]

    return records


def rename_with_block_prefix(records: list[dict], dry_run: bool = True) -> None:
    """Prefix EEG files with ``SubjectXX_BlockYY_`` (in place on disk).

    With ``dry_run=True`` (default) only prints what would be renamed.
    Files that already carry the prefix are left unchanged.
    """
    for r in records:
        if "block" not in r:
            continue
        f = r["file"]
        if is_renamed(f):
            continue
        new_path = f.with_name(block_prefix(r["subject"], r["block"]) + f.name)
        print(f"{'[dry run] ' if dry_run else ''}{f.name} -> {new_path.name}")
        if not dry_run:
            f.rename(new_path)
            r["file"] = new_path


def detect_condition(name: str) -> str:
    name = name.lower()
    if "restingstate" in name:
        return "Rest"
    if "audiostimulation" in name:
        return "Auditory"
    return "unknown"


def load_subject_files(
    records: list[dict],
    num_active: int = N_EEG_ACTIVE,
    num_ref: int = N_REF,
    num_eog: int = N_EOG,
    num_ecg: int = N_ECG,
    subjects=None,
) -> dict:
    """Load all EEG blocks into ``{subject: {block: info}}``.

    ``info["eeg_data"]`` holds the MATLAB v7.3 struct (``y``, ``SR``, ...).
    Restrict loading to some subjects with ``subjects=[...]``.
    """
    import mat73

    subject_files: dict = {}
    for r in records:
        block = r.get("block")
        if block is None:
            continue
        subj = r["subject"]
        if subjects is not None and subj not in subjects:
            continue

        info = {
            "EEG_active": num_active,
            "EEG_ref": num_ref,
            "EOG": num_eog,
            "ECG": num_ecg,
            "eeg_data": None,
            "file": r["file"],
            "meta_subject": subj,
            "meta_block": block,
            "meta_date": r["date"],
            "meta_time": r["time"],
            "condition": detect_condition(r["name"]),
        }
        try:
            info["eeg_data"] = mat73.loadmat(r["file"])
        except Exception as e:  # noqa: BLE001 - report and keep going
            logger.warning("Subject %s, Block %s: could not load %s (%s)",
                           subj, block, r["file"].name, e)
        subject_files.setdefault(subj, {})[block] = info

    return subject_files


def print_summary(subject_files: dict) -> None:
    for subj, blocks in subject_files.items():
        for block, info in blocks.items():
            print(
                f"Subject {subj:>2}, Block {block}: {info['condition']:<9} "
                f"{info['meta_date']} {info['meta_time']}  "
                f"loaded={info['eeg_data'] is not None}"
            )


def load_channel_names(montage_mat: str | Path) -> list[str]:
    """Electrode labels from the g.tec FieldTrip file (``channames`` variable)."""
    from scipy.io import loadmat

    names = loadmat(montage_mat)["channames"]
    return [str(x[0][0]) for x in names]


# =============================================================================
# Auditory events: created on first opening, loaded afterwards
# =============================================================================
def _group_reference_blocks(records, subject_files, exclude_subjects):
    """Yield ``(subject, block, info)`` for all auditory blocks of the other subjects.

    Blocks that are not in ``subject_files`` (e.g. because ``SUBJECTS`` restricted
    loading) are loaded from disk one at a time and released afterwards.
    """
    import mat73

    exclude = set(exclude_subjects)
    for r in records:
        subj, block = r["subject"], r.get("block")
        if block is None or subj in exclude or detect_condition(r["name"]) != "Auditory":
            continue
        info = subject_files.get(subj, {}).get(block)
        if info is None or info.get("eeg_data") is None:
            try:
                info = {"condition": "Auditory", "eeg_data": mat73.loadmat(r["file"])}
            except Exception as e:  # noqa: BLE001
                logger.warning("Reference Subject %s Block %s not loadable (%s)", subj, block, e)
                continue
        yield subj, block, info


def prepare_annotations(
    records: list[dict],
    subject_files: dict,
    annot_root: str | Path,
    group_delay_subjects=(1, 2),
    max_delay_sec: float = 1.0,
    duration_sec: float = ANNOT_DURATION_SEC,
    n_drop_first: int = ANNOT_DROP_FIRST,
    rename: bool = True,
) -> dict:
    """Create the auditory events of new recordings, then rename the files.

    A recording is *new* if its file name has no ``SubjectXX_BlockYY_`` prefix
    yet. For every new auditory block the events are built from the stimulus
    channels (:func:`eeg_auditory.events.create_block_annotations`) and saved to
    ``<annot_root>/SubjectXX_BlockYY_annotations.mat``. Only after all
    annotations were saved are the files renamed, so the prefix marks a
    recording as processed and later runs simply load the saved annotations.

    The reference delay for missing sound onsets is the mean delay of all other
    subjects for ``group_delay_subjects``, and of the subject's other blocks
    for everyone else.

    Sets ``info["annot_file"]`` and ``info["annotations"]`` (auditory blocks)
    in ``subject_files``. Returns ``{"created": [...], "loaded": [...]}``
    with ``(subject, block)`` pairs.
    """
    annot_root = Path(annot_root)
    annot_root.mkdir(parents=True, exist_ok=True)
    group_delay_subjects = set(group_delay_subjects)
    summary = {"created": [], "loaded": []}
    group_cache = {}

    def group_delay():
        if "value" not in group_cache:
            group_cache["value"] = pooled_mean_delay(
                _group_reference_blocks(records, subject_files, group_delay_subjects),
                layout_for, max_delay_sec, "GROUP REFERENCE")[0]
        return group_cache["value"]

    for r in records:
        subj, block = r["subject"], r.get("block")
        info = subject_files.get(subj, {}).get(block) if block is not None else None
        if info is None:
            continue
        info["already_renamed"] = is_renamed(r["file"])
        if info["condition"] != "Auditory":
            continue

        annot_file = annotation_path(annot_root, subj, block)
        info["annot_file"] = annot_file
        label = f"Subject {subj}, Block {block}"

        if info["already_renamed"] and annot_file.exists():
            info["annotations"] = load_annotations_mat(annot_file)
            summary["loaded"].append((subj, block))
            continue
        if info["already_renamed"]:
            logger.warning("%s: file already renamed but %s is missing; recreating it.",
                           label, annot_file.name)
        eeg = info.get("eeg_data")
        if eeg is None:
            logger.warning("%s: no EEG data, annotations not created.", label)
            continue

        if subj in group_delay_subjects:
            reference = group_delay
        else:
            def reference(subj=subj, block=block):
                return estimate_mean_delay_from_other_blocks(
                    subject_files, subj, block, layout_for, max_delay_sec)[0]

        annot = create_block_annotations(
            eeg["y"][layout_for(info).stim], float(eeg["SR"]), label=label,
            reference_delay=reference, max_delay_sec=max_delay_sec,
            duration_sec=duration_sec, n_drop_first=n_drop_first,
        )
        save_annotations_mat(annot, annot_file)
        info["annotations"] = annot
        summary["created"].append((subj, block))
        logger.info("[SAVED] %s: %d events -> %s", label, len(annot), annot_file.name)

    if rename:
        # Only rename blocks that were handled here: loaded, and with saved
        # annotations if auditory. Others stay "new" for the next run.
        done = []
        for r in records:
            info = subject_files.get(r["subject"], {}).get(r.get("block"))
            if info is None or info.get("eeg_data") is None:
                continue
            if info["condition"] == "Auditory" and "annotations" not in info:
                continue
            done.append(r)
        rename_with_block_prefix(done, dry_run=False)
        for r in done:
            subject_files[r["subject"]][r["block"]]["file"] = r["file"]

    print(f"Annotations created: {len(summary['created'])} block(s), "
          f"loaded: {len(summary['loaded'])} block(s).")
    return summary
