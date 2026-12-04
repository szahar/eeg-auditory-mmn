"""Step 3: subject-level ERPs and MMN per condition (no interaction).

For each subject: average reference, epochs split back into blocks, blocks
grouped by condition (config.BLOCK_CONDITIONS), then per condition:

    standard, deviant          averages of all trials
    standard_bal, deviant_bal  averages of balanced trial counts (random subsample)
    mmn                        deviant_bal - standard_bal

Writes per subject: sub-XX_<condition>-ave.fif (the five evokeds above) and
figures/*.png. Writes for all subjects: <out_dir>/mmn_peaks.csv.

Examples
--------
    python scripts/03_erp_mmn.py                      # all cleaned subjects
    python scripts/03_erp_mmn.py --subjects 2 15
    python scripts/03_erp_mmn.py --subjects 2 --show  # also open the figures
"""

import argparse
import logging
import sys

import config
import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")                     # save figures without opening windows

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg_auditory.group import assign_block_conditions  # noqa: E402
from eeg_auditory.paths import SubjectPaths, read_json  # noqa: E402
from eeg_auditory.plotting import SPHERE, TOPO_KW  # noqa: E402
from eeg_auditory.preprocessing import balance_conditions, split_epochs_by_block  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subjects", type=int, nargs="+", help="default: all cleaned subjects")
    p.add_argument("--dataset", default=config.DATASET, choices=sorted(config.DATASET_DIRS))
    p.add_argument("--show", action="store_true", help="open the figures at the end")
    return p.parse_args()


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if not matplotlib.is_interactive() and matplotlib.get_backend().lower() == "agg":
        plt.close(fig)


def condition_blocks(dataset, subj, by_block):
    cmap = config.BLOCK_CONDITIONS.get(dataset, {})
    if subj in cmap:
        return assign_block_conditions(list(by_block), cmap[subj])
    print(f"  No condition map for subject {subj}: using blocks {config.SELECT_BLOCKS} as 'all'.")
    return {"all": list(config.SELECT_BLOCKS)}


def condition_evokeds(epochs, rng):
    std_all, dev_all = epochs["1"], epochs["2"]
    if config.BALANCE_TRIALS:
        std_bal, dev_bal = balance_conditions(epochs, "1", "2", rng)
    else:
        std_bal, dev_bal = std_all, dev_all
    print(f"    STD {len(std_all)} -> {len(std_bal)}, DEV {len(dev_all)} -> {len(dev_bal)}")
    ev = {
        "standard": std_all.average(), "deviant": dev_all.average(),
        "standard_bal": std_bal.average(), "deviant_bal": dev_bal.average(),
    }
    ev["mmn"] = mne.combine_evoked([ev["deviant_bal"], ev["standard_bal"]], weights=[1, -1])
    for name, e in ev.items():
        e.comment = name
    return ev


def plot_condition(ev, cond, subj, fig_dir):
    tag = f"{cond} - subject {subj}"
    for name in ("standard", "deviant"):
        save(ev[name].plot(spatial_colors=True, sphere=SPHERE, show=False,
                           titles=dict(eeg=f"{name.capitalize()} {tag}")),
             fig_dir / f"{cond}_erp_{name}.png")
        save(ev[name].plot_topomap(times=np.arange(0, 0.5, 0.15), average=0.1, show=False,
                                   **TOPO_KW), fig_dir / f"{cond}_topo_{name}.png")
    mmn = ev["mmn"]
    _, lat = mmn.get_peak(tmin=config.MMN_WINDOW[0], tmax=config.MMN_WINDOW[1], mode="neg")
    save(mmn.plot(spatial_colors=True, sphere=SPHERE, show=False, titles=dict(eeg=f"MMN {tag}")),
         fig_dir / f"{cond}_mmn.png")
    save(mmn.plot_topomap(times=np.arange(0.05, 0.35, 0.05), show=False, **TOPO_KW),
         fig_dir / f"{cond}_topo_mmn.png")
    save(mmn.plot_joint(times=[lat], title=f"MMN {tag} (peak at {lat * 1e3:.0f} ms)", show=False,
                        ts_args=dict(spatial_colors=True),
                        topomap_args=dict(contours=0, sensors=False, extrapolate="head",
                                          sphere=SPHERE, vlim=(-4, 4))),
         fig_dir / f"{cond}_mmn_joint.png")


def analyse_subject(paths: SubjectPaths, dataset: str) -> list[dict]:
    subj = paths.subject
    epochs = mne.read_epochs(paths.cleaned_epochs)
    epochs, _ = mne.set_eeg_reference(epochs, ref_channels="average")
    by_block = split_epochs_by_block(epochs, read_json(paths.blocks)["block_order"])
    for block, ep in by_block.items():
        print(f"  Block {block}: {len(ep)} epochs ({len(ep['1'])} standard, {len(ep['2'])} deviant)")

    rng = np.random.default_rng([config.RANDOM_SEED, subj])
    rows = []
    for cond, blocks in condition_blocks(dataset, subj, by_block).items():
        missing = set(blocks) - set(by_block)
        if missing:
            raise SystemExit(f"Subject {subj}, {cond}: no epochs for blocks {sorted(missing)}")
        print(f"  Condition {cond}: blocks {blocks}")
        parts = [by_block[b] for b in blocks]
        sel = parts[0] if len(parts) == 1 else mne.concatenate_epochs(parts)
        ev = condition_evokeds(sel, rng)
        mne.write_evokeds(paths.condition_evokeds(cond), list(ev.values()), overwrite=True)
        plot_condition(ev, cond, subj, paths.figures)

        ch, lat, amp = ev["mmn"].get_peak(tmin=config.MMN_WINDOW[0], tmax=config.MMN_WINDOW[1],
                                          mode="neg", return_amplitude=True)
        print(f"    MMN peak: {lat * 1e3:.1f} ms | {ch} | {amp * 1e6:.2f} µV")
        rows.append({"subject": subj, "condition": cond, "blocks": " ".join(map(str, blocks)),
                     "n_standard": ev["standard_bal"].nave, "n_deviant": ev["deviant_bal"].nave,
                     "peak_channel": ch, "peak_latency_ms": round(lat * 1e3, 1),
                     "peak_amplitude_uV": round(amp * 1e6, 3)})
    return rows


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("WARNING")
    out_dir = config.dataset_paths(args.dataset)["out_dir"]
    subjects = args.subjects or sorted(
        s for s in (int(p.name[4:]) for p in out_dir.glob("sub-*"))
        if SubjectPaths(out_dir, s).cleaned_epochs.exists()
    )

    rows = []
    for subj in subjects:
        paths = SubjectPaths(out_dir, subj).mkdirs()
        if not paths.cleaned_epochs.exists():
            print(f"Subject {subj}: no cleaned epochs, run 02_clean.py first. Skipped.")
            continue
        print(f"\nSubject {subj}")
        rows += analyse_subject(paths, args.dataset)

    if rows:
        csv = out_dir / "mmn_peaks.csv"
        table = pd.DataFrame(rows)
        if csv.exists():                          # replace rows of re-analysed subjects
            old = pd.read_csv(csv)
            table = pd.concat([old[~old["subject"].isin(table["subject"])], table])
        table.sort_values(["subject", "condition"]).to_csv(csv, index=False)
        print(f"\nMMN peaks saved to {csv}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
