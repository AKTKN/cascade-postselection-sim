"""Render the paired abort curves from the numerical summary using rsmf and PGF."""
import csv
from pathlib import Path
import sys

import numpy as np
from cascade_postselection.plot_config import load_style
from cascade_postselection.plotting import PublicationRenderer

STYLES = {
    "wall_multi": ("Proposed (wall\\_multi)", "#006B8D", "-", "o"),
    "virtual": ("Virtual gap", "#484E53", (0, (4, 2)), "s"),
    "caliper": ("Caliper", "#99528C", (0, (2, 1.4)), "D"),
    "closed": ("Closed-boundary gap", "#B74B16", (0, (5, 1.6, 1, 1.6)), "^"),
}
COHORTS = {"audit": "Independent evaluation", "archive": "Archived evaluation with Caliper"}


def draw_panel(fig, axes_box, curves, methods, shot_count, length, first_column, styles=STYLES):
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
    left, low, width, height = axes_box
    ax = fig.add_axes(axes_box)
    h_inches = fig.get_figheight()
    zero = fig.add_axes([left, low - .265/h_inches, width, .22/h_inches], sharex=ax)
    ax.set(yscale="log", ylim=(5e-8, 8e-3), xlim=(-1, 101))
    ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-7, -1)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#D9DDE0", linewidth=.42)
    ax.tick_params(axis="y", which="major", labelsize=8, length=2.5, pad=2.8, labelleft=first_column)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    zero.set(ylim=(-.55, len(methods)-.45), facecolor="#F2F4F5", yticks=[])
    zero.spines["left"].set_visible(False)
    zero.spines["bottom"].set_color("#747A7F")
    zero.tick_params(axis="x", which="major", labelsize=8, length=2.5, pad=3., direction="out")
    zero.xaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
    zero.xaxis.set_minor_locator(NullLocator())
    if first_column:
        zero.text(-.027, .5, "0 obs.", transform=zero.transAxes, ha="right", va="center",
                  fontsize=7, color="#41474B")
    ax.set_title(rf"$L={length}$", fontsize=10, pad=4.0, loc="left")
    ax.set_title(f"{shot_count/1e6:.2f}M shots", fontsize=7.4, pad=4.0, loc="right", color="#434A4E")
    for lane, key in enumerate(methods):
        data = curves[key]
        x = np.array([100*float(r["abort_rate"]) for r in data])
        y = np.array([float(r["post_selected_ler"]) for r in data])
        low_ci = np.array([float(r["ci95_lower"] or np.nan) for r in data])
        high_ci = np.array([float(r["ci95_upper"] or np.nan) for r in data])
        _, color, dash, marker = styles[key]
        ax.fill_between(x, low_ci, high_ci, color=color, alpha=.13, linewidth=0, zorder=1)
        positive = np.where(y > 0, y, np.nan)
        ax.plot(x, positive, color=color, linestyle=dash, lw=1.35 if key in ("wall_multi", "proposed") else 1.,
                marker=marker, markevery=20, markersize=3.1, markeredgewidth=.65,
                markerfacecolor="white", zorder=4 if key in ("wall_multi", "proposed") else 3)
        zeros = x[y == 0]
        if len(zeros):
            assert not np.any(y[x >= zeros[0]] > 0)
            level = len(methods)-1-lane
            zero.plot([zeros[0], zeros[-1]], [level, level], color=color, linestyle=dash,
                      lw=1.0, solid_capstyle="butt")
            zero.plot(zeros[0], level, color=color, marker=marker, markersize=2.7,
                      markeredgewidth=.65, markerfacecolor="white")


def render(directory, rows, distance, lengths, *, proposed="wall_multi", label=None, independent="audit"):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    style = load_style()
    style["dpi"] = 360
    renderer = PublicationRenderer(directory, style)
    cohorts = [independent, "archive"] if distance == 11 else [independent]
    original, *style = STYLES["wall_multi"]
    styles = {proposed: (label or original, *style),
              **{k: v for k, v in STYLES.items() if k != "wall_multi"}}
    methods = [k for k in styles if k != "caliper" or distance == 11]
    height = 6.14 if len(cohorts)==2 else 3.63
    fig = renderer.formatter.figure(wide=True, aspect_ratio=height/renderer.formatter.wide_columnwidth)
    top = lambda inches: 1 - inches/height
    try:
        fig.text(.085, top(.10), rf"\textbf{{Surface-code post-selection}}\quad $d={distance}$",
                 va="top", fontsize=12.2)
        fig.text(.987, top(.13), r"$Z$ memory\quad $p=0.005$", ha="right", va="top", fontsize=9)
        keys = [Line2D([], [], color=styles[k][1], linestyle=styles[k][2], marker=styles[k][3],
                       markerfacecolor="white", markeredgewidth=.65, markersize=3.5, lw=1.2,
                       label=styles[k][0]) for k in methods]
        fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(.085, top(.36)), borderaxespad=0,
                   fontsize=8, ncol=len(keys), handlelength=2.3, handletextpad=.45, columnspacing=1.55)
        left, right, gap = .085, .985, .038
        cell_width = (right-left-2*gap)/3
        for j, cohort in enumerate(cohorts):
            row_top = .71 + j*2.51
            fig.text(left, top(row_top), r"\textbf{"+COHORTS.get(cohort, "Independent evaluation")+"}", va="center", fontsize=9.3)
            for i, length in enumerate(lengths):
                selected = [r for r in rows if int(r["d"])==distance and int(r["L"])==length
                            and r["cohort"]==cohort]
                curves = {k: [r for r in selected if r["method"]==k] for k in methods}
                curves = {k: sorted(data,key=lambda r:float(r["abort_rate"])) for k,data in curves.items() if data}
                assert all(len(data)==100 for data in curves.values())
                x0 = left+i*(cell_width+gap)
                box = [x0, top(row_top+1.76), cell_width, 1.44/height]
                draw_panel(fig, box, curves, list(curves), int(selected[0]["physical_shots"]), length, i==0, styles)
        fig.text(.009, top(.71+.92+(len(cohorts)-1)*1.255), "Post-selected LER", rotation=90,
                 fontsize=10, ha="left", va="center")
        fig.text((left+right)/2, .44/height, r"Abort rate (\%)", ha="center", va="center", fontsize=10)
        fig.text(left, .12/height, r"Bands: pointwise 95\% bootstrap intervals ($\geq 20$ accepted failures)."
                 "  Lower strips mark the range with zero observed failures.", ha="left", va="bottom", fontsize=7.4)
        renderer.export(fig, f"surface_d{distance}_abort_ler")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    with (directory/"post_selection_by_abort_rate.csv").open() as source:
        rows = list(csv.DictReader(source))
    for d, lengths in ((11, (4,6,11)), (15, (5,8,15))):
        render(directory, rows, d, lengths)
