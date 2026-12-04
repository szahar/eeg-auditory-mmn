"""Step 2: interactive cleaning of one subject (bad channels, ICA, bad epochs).

Stages (each one saves its result; finished stages are reused on the next run):

  channels  Epoch browser (close the window to continue), then the bad-channel
            app in your browser (Finalize twice).      -> sub-XX_bad_channels.json
  ica       ICA + ICLabel. Artifact components are pre-selected; click
            components in the plots to change the selection, close the
            source browser, then confirm in the terminal. -> sub-XX_ica.fif
            ICA is applied, bad channels interpolated.  -> sub-XX_cleaned_raw.fif
  epochs    Event epochs + amplitude rejection, then the bad-epoch app.
                                                       -> sub-XX_cleaned-epo.fif
                                                          sub-XX_rejection.json

Examples
--------
    python scripts/02_clean.py --subject 2
    python scripts/02_clean.py --subject 2 --redo ica      # redo ICA and epochs
    python scripts/02_clean.py --subject 2 --no-browse     # skip the epoch browser
"""

import argparse
import logging

import config
import matplotlib.pyplot as plt
import mne

from eeg_auditory import run_app
from eeg_auditory.paths import SubjectPaths, read_json, write_json
from eeg_auditory.preprocessing import (
    fit_ica,
    label_ica_components,
    pick_active_eeg,
    rejection_report,
)
from eeg_auditory.viewers import browse_epochs

STAGES = ("channels", "ica", "epochs")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--dataset", default=config.DATASET, choices=sorted(config.DATASET_DIRS))
    p.add_argument("--redo", choices=STAGES + ("all",),
                   help="redo this stage and all following ones")
    p.add_argument("--no-browse", action="store_true", help="skip the epoch browser")
    return p.parse_args()


def stages_to_redo(redo):
    if redo is None:
        return set()
    if redo == "all":
        return set(STAGES)
    return set(STAGES[STAGES.index(redo):])


# ---------------------------------------------------------------- stage 1
def select_bad_channels(paths, raw_eeg, epochs_eeg, redo, browse):
    if paths.bad_channels.exists() and not redo:
        bad = read_json(paths.bad_channels)["bad_channels"]
        print(f"Bad channels (from {paths.bad_channels.name}): {bad}")
        return bad

    if browse:
        print("Epoch browser open: close the window to continue.")
        browse_epochs(epochs_eeg, n_visible_ch=20, title=f"Subject {paths.subject}")

    final = run_app(raw_eeg, epochs_eeg, metrics=config.CHANNEL_METRICS, removal_mode="channels")
    write_json(paths.bad_channels, {"bad_channels": final["bad_ch"]})
    return final["bad_ch"]


# ---------------------------------------------------------------- stage 2
def ask_exclusions(current):
    answer = input(f"\nExclude components {current}? "
                   "[Enter = yes, or type the list, e.g. 0 3 7, or 'none']: ").strip()
    if not answer:
        return list(current)
    if answer.lower() == "none":
        return []
    return sorted({int(x) for x in answer.replace(",", " ").split()})


def run_ica(paths, raw_bads, redo):
    if paths.ica.exists() and not redo:
        ica = mne.preprocessing.read_ica(paths.ica)
        print(f"ICA (from {paths.ica.name}), excluded components: {ica.exclude}")
        return ica

    ica, raw_hp = fit_ica(raw_bads, highpass=config.ICA_HIGHPASS,
                          n_components=config.ICA_N_COMPONENTS)
    labels = label_ica_components(ica, raw_hp, threshold=config.ICLABEL_THRESHOLD)
    labels.to_csv(paths.ic_labels)
    print(labels.to_string(float_format="%.2f"))

    ica.exclude = labels.index[labels["decision"] == "exclude"].tolist()
    review = labels.index[labels["decision"] == "review"].tolist()
    print(f"\nPre-selected for exclusion: {ica.exclude} | review manually: {review}")
    print("Click components to (de)select them; close the source browser to continue.")

    ica.plot_components(sphere=(0, 0.02, 0, 0.095), show=False)
    ica.plot_properties(raw_hp, picks=sorted(set(ica.exclude) | set(review)) or None, show=False)
    ica.plot_sources(raw_hp, block=True)
    plt.close("all")

    ica.exclude = ask_exclusions(ica.exclude)
    ica.save(paths.ica, overwrite=True)
    print(f"Saved ICA, excluded components: {ica.exclude}")
    return ica


def apply_ica(paths, ica, raw_bads):
    raw_clean = ica.apply(raw_bads.copy())
    if ica.exclude:
        fig = ica.plot_overlay(raw_bads, exclude=ica.exclude, show=False)
        fig.savefig(paths.figures / "ica_overlay.png", dpi=150)
        plt.close(fig)
    raw_clean.interpolate_bads(method="spline", mode="accurate", reset_bads=True)
    raw_clean.save(paths.cleaned_raw, overwrite=True)
    return raw_clean


# ---------------------------------------------------------------- stage 3
def clean_epochs(paths, raw_clean, redo):
    if paths.cleaned_epochs.exists() and not redo:
        print(f"Cleaned epochs already in {paths.cleaned_epochs.name} (use --redo epochs).")
        return

    epochs_auto = mne.Epochs(raw_clean, tmin=config.EPOCH_TMIN, tmax=config.EPOCH_TMAX,
                             reject=config.REJECT, baseline=config.BASELINE, preload=True)
    epochs_auto.save(paths.auto_epochs, overwrite=True)

    final = run_app(raw_clean, epochs_auto, metrics=config.EPOCH_METRICS, removal_mode="epochs")
    final["epochs"].save(paths.cleaned_epochs, overwrite=True)

    report = rejection_report(epochs_auto, n_rejected_manual=len(final["bad_ep"]))
    report["by_channel"] = report["by_channel"].to_dict(orient="records")
    report["manual_bad_epochs"] = final["bad_ep"]
    write_json(paths.rejection, report)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("WARNING")
    paths = SubjectPaths(config.dataset_paths(args.dataset)["out_dir"], args.subject).mkdirs()
    if not paths.preproc_raw.exists():
        raise SystemExit(f"{paths.preproc_raw} not found: run 01_preprocess.py first.")
    redo = stages_to_redo(args.redo)

    raw = mne.io.read_raw_fif(paths.preproc_raw, preload=True)
    raw_eeg = pick_active_eeg(raw, config.PARAMS.ref_channels)

    print(f"\n=== Subject {args.subject}: bad channels ===")
    epochs_eeg = pick_active_eeg(mne.read_epochs(paths.qc_epochs), config.PARAMS.ref_channels)
    raw_eeg.info["bads"] = select_bad_channels(paths, raw_eeg, epochs_eeg,
                                               "channels" in redo, not args.no_browse)

    print(f"\n=== Subject {args.subject}: ICA ===")
    ica = run_ica(paths, raw_eeg, "ica" in redo)
    raw_clean = apply_ica(paths, ica, raw_eeg)

    print(f"\n=== Subject {args.subject}: bad epochs ===")
    clean_epochs(paths, raw_clean, "epochs" in redo)
    print(f"\nDone. Results in {paths.root}")


if __name__ == "__main__":
    main()
