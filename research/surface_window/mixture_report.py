"""Export publication data first, then render the original and corrected-window comparisons."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from data import POINTS
from hidden_mixture import WORK
from select_model import write_csv

DOC = Path("docs/research/rare_learning")


def original():
    from plot_abort_rate import render

    rows = []
    for cohort in ("fresh", "archive"):
        with (WORK / f"{cohort}_curves.csv").open() as f:
            rows.extend(
                row
                for row in csv.DictReader(f)
                if row["method"] in ("proposed", "virtual", "caliper", "closed")
            )
    write_csv(DOC / "original_curves.csv", rows)
    for d, lens in ((11, (4, 6, 11)), (15, (5, 8, 15))):
        render(
            DOC,
            rows,
            d,
            lens,
            proposed="proposed",
            label="Visible ensemble",
            independent="fresh",
        )
    for cohort in ("fresh", "archive"):
        shutil.copyfile(WORK / f"{cohort}_metrics.csv", DOC / f"{cohort}_metrics.csv")
    summaries = []
    with (DOC / "fresh_metrics.csv").open() as f:
        results = list(csv.DictReader(f))
    keys = list(dict.fromkeys(row["method"] for row in results))
    for k in keys:
        sample = [r for r in results if r["method"] == k]
        pairs = []
        for d, length in POINTS:
            with np.load(WORK / f"d{d}_L{length}_fresh_boot.npz") as b:
                pairs.append(b[k] - b["baseline"])
        lo, hi = np.quantile(np.mean(pairs, axis=0), [0.025, 0.975], axis=0)
        summaries.append(
            dict(
                method=k,
                mean_risk80=np.mean([float(r["risk80"]) for r in sample]),
                mean_nAURC=np.mean([float(r["normalized_area"]) for r in sample]),
                accepted_failures80=sum(float(r["errors80"]) for r in sample),
                delta_risk80_low95=lo[0],
                delta_risk80_high95=hi[0],
                delta_nAURC_low95=lo[1],
                delta_nAURC_high95=hi[1],
            )
        )
    write_csv(DOC / "fresh_means.csv", summaries)


def corrected():
    from buffer0_figures import METHODS, STYLES, render, summarize

    methods = dict(
        visible=[
            "proposed",
            "virtual",
            "open_class_gap",
            "closed_abs",
            "closed_for_open",
        ],
        closed=["proposed", *METHODS["closed"]],
    )
    styles = {
        "proposed": ("Window model", "#1D7795", "-", "o"),
        "wall_multi": ("Closed-risk model", "#62728F", "-", "x"),
        **{k: v for k, v in STYLES.items() if k != "wall_multi"},
    }
    dest = DOC / "corrected"
    dest.mkdir(exist_ok=True)
    rows = []
    for d, length in POINTS:
        with np.load(WORK / f"d{d}_L{length}_window_strip_predictions.npz") as f:
            z = f["archive"]
        rows.extend(summarize(d, length, extra={"proposed": z}, methods=methods))
    write_csv(dest / "curves.csv", rows)
    for d in (11, 15):
        render(dest, d, styles=styles, methods=methods)
    for n in (
        "window_failure.csv",
        "window_failure.json",
        "window_strip_test.csv",
        "window_strip_freeze.json",
    ):
        shutil.copyfile(WORK / n, dest / n)


def scaling():
    records = json.loads((WORK / "scaling_fit.json").read_text())
    rows = []
    for r in records:
        for i, t in enumerate(r["training"]):
            rows.append(
                dict(
                    fraction=r["fraction"],
                    offset_seed=r["shift"],
                    **t,
                    **r["validation"][i],
                )
            )
    write_csv(DOC / "learning_curve.csv", rows)
    from cascade_postselection.plot_config import load_style
    from cascade_postselection.plotting import PublicationRenderer
    from matplotlib import pyplot as plt

    renderer = PublicationRenderer(DOC, load_style())
    fig = renderer.formatter.figure(wide=True, aspect_ratio=0.45)
    ax = fig.add_axes([0.125, 0.2, 0.84, 0.67])
    x = []
    y = []
    for fraction in (0.125, 0.25, 0.5, 1.0):
        take = [r for r in records if r["fraction"] == fraction]
        vals = [np.mean([p["normalized_area"] for p in r["validation"]]) for r in take]
        n = sum(p["physical"] for p in take[0]["training"]) / 1e6
        ax.scatter([n] * len(vals), vals, marker="x", s=24, color=".43", zorder=2)
        x.append(n)
        y.append(np.mean(vals))
    ax.plot(
        x,
        y,
        color="#076782",
        lw=1.25,
        marker="o",
        ms=4,
        mfc="white",
        label="Mean over training subsets",
    )
    ax.scatter([], [], color=".43", marker="x", s=24, label="Individual subset")
    ax.set(
        xscale="log",
        xlabel="Physical training shots (millions)",
        ylabel="Normalized risk--coverage area",
    )
    ax.set_xticks(x, labels=[f"{a:.2f}" for a in x])
    ax.minorticks_off()
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.text(0.125, 0.92, "Visible-only learner at fixed architecture", fontsize=11)
    renderer.export(fig, "training_size")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=("original", "corrected", "scaling"))
    args = ap.parse_args()
    DOC.mkdir(exist_ok=True, parents=True)
    {"original": original, "corrected": corrected, "scaling": scaling}[args.section]()
