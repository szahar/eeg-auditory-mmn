"""Step 1: load recordings, create/load auditory events, preprocess and concatenate blocks.

Runs without interaction, for all subjects (or those given with --subjects).
Subjects that already have preprocessed output are skipped unless --overwrite.

Writes per subject (``<out_dir>/sub-XX/``):
    sub-XX_preproc_raw.fif   concatenated, filtered recording (all blocks)
    sub-XX_qc-epo.fif        20 s fixed-length epochs (for channel quality control)
    sub-XX_blocks.json       block numbers in concatenation order + conditions

Examples
--------
    python scripts/01_preprocess.py
    python scripts/01_preprocess.py --subjects 2 15 --overwrite
    python scripts/01_preprocess.py --dataset ISI --no-rename
"""

import argparse
import logging

import config
import mne

from eeg_auditory import layout_for
from eeg_auditory.io import (
    discover_recordings,
    load_channel_names,
    load_subject_files,
    prepare_annotations,
    print_summary,
)
from eeg_auditory.paths import SubjectPaths, write_json
from eeg_auditory.preprocessing import build_raw, concatenate_blocks, preprocess_block


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default=config.DATASET, choices=sorted(config.DATASET_DIRS))
    p.add_argument("--subjects", type=int, nargs="+", help="subject numbers (default: all)")
    p.add_argument("--overwrite", action="store_true", help="re-run subjects with existing output")
    p.add_argument("--no-rename", action="store_true", help="never rename the raw files")
    return p.parse_args()


def preprocess_subject(subj, blocks, eeg_names, paths: SubjectPaths):
    processed = {}
    for block, info in sorted(blocks.items()):
        eeg_struct = info.get("eeg_data")
        if eeg_struct is None:
            print(f"  Block {block}: no EEG data, skipped.")
            continue
        annot = info.get("annotations")               # None for resting-state blocks
        if info["condition"] == "Auditory" and annot is None:
            print(f"  Block {block}: no auditory events, skipped.")
            continue

        raw = build_raw(eeg_struct, layout_for(info), eeg_names, config.PARAMS.data_scale)
        raw_filt, epochs_filt = preprocess_block(raw, annot, config.PARAMS)
        processed[block] = {"raw_filt": raw_filt, "epochs_filt": epochs_filt,
                            "condition": info["condition"]}
        n_events = 0 if annot is None else len(annot)
        print(f"  Block {block} ({info['condition']}): {raw_filt.times[-1]:.0f} s, "
              f"{n_events} events, {len(epochs_filt)} QC epochs")

    if not processed:
        print(f"  Subject {subj}: nothing to save.")
        return

    raw_cat, epochs_cat, order = concatenate_blocks(processed)
    paths.mkdirs()
    raw_cat.save(paths.preproc_raw, overwrite=True)
    epochs_cat.save(paths.qc_epochs, overwrite=True)
    write_json(paths.blocks, {
        "block_order": [int(b) for b in order],
        "conditions": {int(b): processed[b]["condition"] for b in order},
    })
    print(f"  Subject {subj}: blocks {order} saved to {paths.root}")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("WARNING")
    dirs = config.dataset_paths(args.dataset)

    records = discover_recordings(dirs["input_root"])
    all_subjects = sorted({r["subject"] for r in records if "block" in r})
    subjects = [s for s in (args.subjects or all_subjects) if s in all_subjects]
    if not args.overwrite:
        done = [s for s in subjects if SubjectPaths(dirs["out_dir"], s).preproc_raw.exists()]
        if done:
            print(f"Already preprocessed (use --overwrite to redo): {done}")
        subjects = [s for s in subjects if s not in done]
    if not subjects:
        print("Nothing to do.")
        return

    subject_files = load_subject_files(records, subjects=subjects)
    print_summary(subject_files)

    prepare_annotations(
        records, subject_files, dirs["annot_root"],
        group_delay_subjects=config.SUBJECTS_USE_GROUP_DELAY,
        max_delay_sec=config.PARAMS.max_delay_sec,
        duration_sec=config.ANNOT_DURATION_SEC,
        n_drop_first=config.ANNOT_DROP_FIRST,
        rename=config.RENAME_FILES and not args.no_rename,
    )

    eeg_names = load_channel_names(config.MONTAGE_FILE)
    for subj in subjects:
        print(f"\nSubject {subj}")
        preprocess_subject(subj, subject_files.get(subj, {}), eeg_names,
                           SubjectPaths(dirs["out_dir"], subj))
        for info in subject_files.get(subj, {}).values():
            info["eeg_data"] = None                   # free memory


if __name__ == "__main__":
    main()
