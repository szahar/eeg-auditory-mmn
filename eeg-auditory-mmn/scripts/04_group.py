"""Step 4: group-level analysis of the subject MMNs (no interaction).

Uses the per-condition evokeds written by 03_erp_mmn.py. Subjects in
config.EXCLUDE_SUBJECTS (or --exclude) are left out of everything.

Outputs in <out_dir>/group/:
    grand_<condition>-ave.fif     grand averages (standard, deviant, ..., mmn)
    cluster_results.csv           cluster permutation tests (+ effect sizes):
                                    <cond>_MMN vs 0, <A>-<B>_MMN (paired), pooled_MMN vs 0
    peak_window_tests.csv         mean amplitude around each ROI channel's MMN peak
    pointwise_ttests.csv          paired t-tests at every time point, FDR per channel
    subject_peaks.csv             MMN peak per subject and condition (PEAK_CHANNELS)
    rejection_summary.csv         epoch rejection per subject
    settings.json                 subjects, exclusions and parameters of this run
    figures/*.png
    long/*.csv                    (with --export-csv) data in long format, e.g. for R

Examples
--------
    python scripts/04_group.py
    python scripts/04_group.py --dataset ROI --exclude 3 4
    python scripts/04_group.py --n-permutations 1000 --export-csv
"""

import argparse
import logging
import sys

import config
import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg_auditory import group  # noqa: E402
from eeg_auditory.paths import SubjectPaths, read_json, write_json  # noqa: E402
from eeg_auditory.plotting import (  # noqa: E402
    SPHERE,
    TOPO_KW,
    plot_cluster,
    plot_cluster_counts,
    plot_mean_sem,
    plot_pointwise,
)

MEASURES = ("standard", "deviant", "standard_bal", "deviant_bal", "mmn")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default=config.DATASET, choices=sorted(config.DATASET_DIRS))
    p.add_argument("--subjects", type=int, nargs="+", help="default: all with subject results")
    p.add_argument("--exclude", type=int, nargs="+", help="override config.EXCLUDE_SUBJECTS")
    p.add_argument("--n-permutations", type=int, default=config.N_PERMUTATIONS)
    p.add_argument("--export-csv", action="store_true", help="also write long-format CSV files")
    p.add_argument("--show", action="store_true", help="open the figures at the end")
    return p.parse_args()


# ---------------------------------------------------------------- loading
def conditions_for(dataset):
    cmap = config.BLOCK_CONDITIONS.get(dataset, {})
    conds = sorted({c for v in cmap.values() for c in v})
    contrast = config.CONDITION_CONTRAST.get(dataset)
    if contrast and set(contrast) <= set(conds):          # contrast order first
        conds = list(contrast) + [c for c in conds if c not in contrast]
    return conds or ["all"]


def load(out_dir, subjects, conditions):
    data = {c: {m: [] for m in MEASURES} for c in conditions}
    kept = []
    for subj in subjects:
        paths = SubjectPaths(out_dir, subj)
        files = {c: paths.condition_evokeds(c) for c in conditions}
        missing = [c for c, f in files.items() if not f.exists()]
        if missing:
            print(f"  Subject {subj}: no results for {missing}, skipped.")
            continue
        for c, f in files.items():
            evs = {e.comment: e for e in mne.read_evokeds(f, verbose=False)}
            for m in MEASURES:
                data[c][m].append(evs[m])
        kept.append(subj)
    return kept, data


# ---------------------------------------------------------------- figures
def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)


def figures(X, ev, conditions, contrast, times, ch_names, fig_dir):
    roi = [ch_names.index(c) for c in config.ROI_CHANNELS if c in ch_names]

    # Grand-average MMN: butterfly + topographies
    for c in conditions:
        ga = mne.grand_average(ev[c]["mmn"])
        save(ga.plot_joint(times="peaks", title=f"Grand-average MMN - {c} (n={len(ev[c]['mmn'])})",
                           show=False, ts_args=dict(spatial_colors=True),
                           topomap_args=dict(sphere=SPHERE, contours=0, sensors=False)),
             fig_dir / f"grand_mmn_{c}_joint.png")
        save(ga.plot_topomap(times=config.TOPO_TIMES, show=False, **TOPO_KW),
             fig_dir / f"grand_mmn_{c}_topo.png")

    # Fronto-central ROI waveforms
    fig, axes = plt.subplots(1, len(conditions) + 1, figsize=(6 * (len(conditions) + 1), 4),
                             sharey=True)
    for ax, c in zip(axes, conditions, strict=False):
        plot_mean_sem(ax, times, {"standard": X[c]["standard_bal"][:, :, roi].mean(2),
                                  "deviant": X[c]["deviant_bal"][:, :, roi].mean(2)})
        ax.set_title(f"{c}: standard vs deviant")
    plot_mean_sem(axes[-1], times, {c: X[c]["mmn"][:, :, roi].mean(2) for c in conditions})
    axes[-1].set_title("MMN")
    fig.suptitle(f"Fronto-central ROI ({len(roi)} channels), mean ± SEM")
    fig.tight_layout()
    save(fig, fig_dir / "roi_waveforms.png")

    # Global field power of the MMN
    curves = {c: group.gfp(X[c]["mmn"]) for c in conditions}
    if contrast:
        a, b = contrast
        curves[f"{a}-{b}"] = group.gfp(X[a]["mmn"] - X[b]["mmn"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_mean_sem(ax, times, curves, ylabel="GFP (µV)")
    ax.set_title("Global field power of the MMN")
    save(fig, fig_dir / "gfp_mmn.png")


# ---------------------------------------------------------------- statistics
def cluster_analyses(X, conditions, contrast):
    analyses = {f"{c}_MMN": X[c]["mmn"] for c in conditions}
    if contrast:
        a, b = contrast
        analyses[f"{a}-{b}_MMN"] = X[a]["mmn"] - X[b]["mmn"]
    if len(conditions) > 1:
        analyses["pooled_MMN"] = np.mean([X[c]["mmn"] for c in conditions], axis=0)
    return analyses


def run_clusters(analyses, info, times, n_perm, fig_dir):
    tables = []
    for name, data in analyses.items():
        res = group.cluster_test(data, info, times, config.CLUSTER_WINDOW, n_permutations=n_perm,
                                 alpha=config.ALPHA, seed=config.RANDOM_SEED, name=name)
        tables.append(res["table"])
        sig = res["table"].index[res["table"]["significant"]]
        for i in sig:
            save(plot_cluster(res, i, data, times, info), fig_dir / f"cluster_{name}_{i + 1}.png")
        if len(sig):
            save(plot_cluster_counts(res), fig_dir / f"cluster_{name}_counts.png")
        best = res["table"].sort_values("p").head(3)
        for _, r in best.iterrows():
            print(f"    cluster {int(r.cluster)}: {r.t_start_ms:.0f}-{r.t_end_ms:.0f} ms, "
                  f"{r.polarity}, {int(r.n_channels)} ch, p = {r.p:.4f}, d_z = {r.cohen_dz:.2f}")
    return pd.concat(tables, ignore_index=True)


def run_pointwise(X, conditions, contrast, times, ch_names, fig_dir):
    roi = [c for c in config.ROI_CHANNELS if c in ch_names]
    tables = [group.pointwise_ttests(X[c]["deviant_bal"], X[c]["standard_bal"], times, ch_names,
                                     roi, label=f"{c}: deviant-standard") for c in conditions]
    if contrast:
        a, b = contrast
        label = f"MMN {a}-{b}"
        df = group.pointwise_ttests(X[a]["mmn"], X[b]["mmn"], times, ch_names, roi, label=label)
        tables.append(df)
        sig = {ch: (g.sort_values("time_ms")["q"] < config.ALPHA).to_numpy()
               for ch, g in df.groupby("channel", sort=False)}
        curves = {ch: {f"MMN {a}": X[a]["mmn"][:, :, ch_names.index(ch)],
                       f"MMN {b}": X[b]["mmn"][:, :, ch_names.index(ch)]} for ch in roi}
        save(plot_pointwise(curves, times, sig, f"{label}: red = q < {config.ALPHA} (FDR)"),
             fig_dir / "pointwise_contrast.png")
    return pd.concat(tables, ignore_index=True)


def rejection_summary(out_dir, subjects):
    rows = []
    for s in subjects:
        f = SubjectPaths(out_dir, s).rejection
        if f.exists():
            r = read_json(f)
            rows.append({"subject": s, "initial": r["n_total"], "auto_rejected": r["n_auto"],
                         "manual_rejected": r["n_manual"], "remaining": r["n_final"],
                         "pct_rejected": 100 * (r["n_auto"] + r["n_manual"]) / r["n_total"]})
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("WARNING")
    out_dir = config.dataset_paths(args.dataset)["out_dir"]
    gdir = out_dir / "group"
    fig_dir = gdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    conditions = conditions_for(args.dataset)
    contrast = config.CONDITION_CONTRAST.get(args.dataset)
    if not contrast or not set(contrast) <= set(conditions):
        contrast = None
    exclude = set(args.exclude if args.exclude is not None
                  else config.EXCLUDE_SUBJECTS.get(args.dataset, []))
    candidates = args.subjects or sorted(int(p.name[4:]) for p in out_dir.glob("sub-*"))
    subjects = [s for s in candidates if s not in exclude]

    print(f"Dataset {args.dataset} | conditions {conditions} | contrast {contrast}")
    print(f"Excluded subjects: {sorted(exclude) or 'none'}")
    subjects, ev = load(out_dir, subjects, conditions)
    if len(subjects) < 2:
        raise SystemExit(f"Need at least 2 subjects, found {subjects}.")
    print(f"Included subjects (n = {len(subjects)}): {subjects}")

    ref = ev[conditions[0]]["mmn"][0]
    ch_names, times, info = ref.ch_names, ref.times, ref.info
    X = {c: {m: group.stack_evokeds(ev[c][m], ch_names) for m in MEASURES} for c in conditions}

    for c in conditions:
        grands = [mne.grand_average(ev[c][m]) for m in MEASURES]
        for g, m in zip(grands, MEASURES, strict=True):
            g.comment = m
        mne.write_evokeds(gdir / f"grand_{c}-ave.fif", grands, overwrite=True)

    print("\nFigures")
    figures(X, ev, conditions, contrast, times, ch_names, fig_dir)

    print(f"\nCluster permutation tests ({args.n_permutations} permutations, "
          f"{config.CLUSTER_WINDOW[0] * 1e3:.0f}-{config.CLUSTER_WINDOW[1] * 1e3:.0f} ms)")
    clusters = run_clusters(cluster_analyses(X, conditions, contrast), info, times,
                            args.n_permutations, fig_dir)
    clusters.to_csv(gdir / "cluster_results.csv", index=False)

    print("\nUnivariate tests")
    roi = [c for c in config.ROI_CHANNELS if c in ch_names]
    peaks = group.peak_window_tests(
        {c: {"standard": X[c]["standard_bal"], "deviant": X[c]["deviant_bal"]} for c in conditions},
        times, ch_names, roi, search=config.PEAK_SEARCH, half_width=config.PEAK_HALF_WIDTH)
    peaks.to_csv(gdir / "peak_window_tests.csv", index=False)
    run_pointwise(X, conditions, contrast, times, ch_names, fig_dir).to_csv(
        gdir / "pointwise_ttests.csv", index=False)
    group.subject_peaks({c: ev[c]["mmn"] for c in conditions}, subjects, config.PEAK_CHANNELS,
                        config.MMN_WINDOW).to_csv(gdir / "subject_peaks.csv", index=False)
    rejection_summary(out_dir, subjects).to_csv(gdir / "rejection_summary.csv", index=False)

    if args.export_csv:
        long_dir = gdir / "long"
        long_dir.mkdir(exist_ok=True)
        for c in conditions:
            for m in MEASURES:
                group.long_format(X[c][m], subjects, times, ch_names, condition=c, measure=m
                                  ).to_csv(long_dir / f"{c}_{m}.csv", index=False)
        print(f"Long-format CSV files in {long_dir}")

    write_json(gdir / "settings.json", {
        "dataset": args.dataset, "subjects": subjects, "excluded": sorted(exclude),
        "conditions": conditions, "contrast": contrast, "n_permutations": args.n_permutations,
        "cluster_window": config.CLUSTER_WINDOW, "alpha": config.ALPHA,
        "roi_channels": roi, "peak_channels": config.PEAK_CHANNELS,
        "peak_search": config.PEAK_SEARCH, "peak_half_width": config.PEAK_HALF_WIDTH,
        "mmn_window": config.MMN_WINDOW, "balance_trials": config.BALANCE_TRIALS,
    })
    print(f"\nDone. Results in {gdir}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
