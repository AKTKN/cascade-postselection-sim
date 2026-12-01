"""Render publication plots in an isolated headless rsmf/PGF process."""

from contextlib import contextmanager
import json
from math import ceil, log10, nan
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .plot_config import AXES, load_style
from .plot_data import legend_labels, run_plot_data, series_style, sweep_plot_data, tex_label
from .storage import atomic_writer, write_json


def _render_in_child(output, style, plots):
    payload = dict(output=str(Path(output).resolve()), style=style, plots=plots)
    result = subprocess.run([sys.executable, "-m", "cascade_postselection.plotting"],
                            input=json.dumps(payload, allow_nan=False), text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Publication rendering failed. Check pdflatex, PGF, fonts, and the plot preamble.\n"
                           f"{result.stderr.strip()}")
    return json.loads(result.stdout)


def render_run(directory, *, report=None, style=None):
    """Render a single run from committed analysis statistics, including legacy summaries."""
    directory = Path(directory)
    plots = run_plot_data(directory, report)
    return _render_in_child(directory, load_style() if style is None else style, plots)


def render_sweep(config):
    """Write the physical-error plot and its numerical inputs."""
    sweep = sweep_plot_data(config["runs"], config["selections"])
    directory = Path(config["output"])
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "physical_error.json", sweep)
    return _render_in_child(directory, config["style"], {"physical_error": sweep["series"]})


def check_plotting(output, style):
    """Exercise the full export stack with a labeled synthetic fixture."""
    return _render_in_child(output, style, {"check": True})


def _style_for_figure(style, name, *, wide=False):
    specific = style["figures"].get(name, {})
    layout = {key: specific.get(key, style[key]) for key in ("width_ratio", "aspect_ratio", "wide")}
    if layout["wide"] is None:
        layout["wide"] = wide
    axes = {**AXES[name], **specific.get("axes", {})}
    return layout, {key: tex_label(value) for key, value in axes.items()}


def _converter():
    if pdftocairo := shutil.which("pdftocairo"):
        def convert(pdf, png, dpi):
            return [pdftocairo, "-png", "-singlefile", "-r", str(dpi), str(pdf), str(png.with_suffix(""))]
        return convert
    if gs := shutil.which("gs"):
        def convert(pdf, png, dpi):
            return [gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m",
                    f"-r{dpi}", f"-sOutputFile={png}", str(pdf)]
        return convert
    raise RuntimeError("PNG export requires pdftocairo or Ghostscript on PATH")


def _export(fig, output, stem, dpi, convert):
    """Rasterize the exact PDF canvas. Publish both files after conversion succeeds."""
    with TemporaryDirectory(prefix="cascade-figure-") as temp:
        pdf, png = Path(temp) / "figure.pdf", Path(temp) / "figure.png"
        fig.savefig(pdf, format="pdf", bbox_inches=None)
        subprocess.run(convert(pdf, png, dpi), check=True, stdout=subprocess.DEVNULL)
        for path in (pdf, png):
            with path.open("rb") as source, atomic_writer(output / (stem + path.suffix)) as destination:
                shutil.copyfileobj(source, destination)
    return [str(output / (stem + extension)) for extension in (".pdf", ".png")]


class PublicationRenderer:
    def __init__(self, output, style):
        if not shutil.which("pdflatex"):
            raise RuntimeError("publication mode requires pdflatex on PATH")
        self.convert = _converter()
        self.output = output
        self.style = style
        self.output.mkdir(parents=True, exist_ok=True)
        import rsmf
        import matplotlib as mpl

        self.formatter = rsmf.setup(style["manuscript"] or style["document_class"])
        if mpl.get_backend().lower() != "pgf":
            raise RuntimeError("rsmf did not initialize the Matplotlib PGF backend")
        mpl.rcParams.update({
            "font.family": "serif",
            "legend.fontsize": self.formatter.fontsizes.footnotesize,
            "legend.title_fontsize": self.formatter.fontsizes.footnotesize,
            "pgf.preamble": "\n".join((r"\usepackage[T1]{fontenc}", r"\usepackage{lmodern}",
                                       r"\usepackage{amsmath,stmaryrd}", style["preamble"])),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "savefig.bbox": "standard",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
        })

    @contextmanager
    def figure(self, name, *, wide=False):
        import matplotlib.pyplot as plt

        layout, labels = _style_for_figure(self.style, name, wide=wide)
        fig = self.formatter.figure(**layout)
        try:
            fig.set_layout_engine("constrained", w_pad=0.045, h_pad=0.045)
            yield fig, labels
        finally:
            plt.close(fig)

    def export(self, fig, name):
        return _export(fig, self.output, name, self.style["dpi"], self.convert)

    def _legend(self, fig, ax, code, ncols):
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            return
        from matplotlib.backends.backend_pgf import RendererPgf

        renderer = RendererPgf(fig, None)
        max_width = (fig.get_figwidth() - 0.09) * fig.dpi
        for columns in range(ncols, 0, -1):
            legend = fig.legend(handles, labels, title=code, loc="outside upper center", ncols=columns,
                                columnspacing=1.0, handlelength=1.8, labelspacing=0.3)
            if legend.get_window_extent(renderer).width <= max_width:
                return
            legend.remove()
        raise ValueError("Legend exceeds the figure width. Use a wide layout or shorter display labels.")

    def rate_plot(self, name, series):
        from matplotlib.lines import Line2D
        from matplotlib.ticker import (
            AutoMinorLocator, FixedLocator, LogFormatterMathtext, LogFormatterSciNotation, LogLocator, MultipleLocator, NullFormatter,
        )

        labels, code = legend_labels([s["identity"] for s in series], self.style["labels"])
        with self.figure(name, wide=len(series) > 3) as (fig, axes):
            ax = fig.add_subplot()
            ax.set(xlabel=axes["x"], ylabel=axes["y"], yscale="log")
            ax.tick_params(which="minor", bottom=True, left=True, length=2, width=0.45)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=70))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if name == "physical_error":
                ax.set_xscale("log")
            else:
                ax.set_xlim(-0.02, 1.02)
                ax.xaxis.set_major_locator(MultipleLocator(0.2))
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            has_bounds = False
            visible_physical = set()
            for s, label in zip(series, labels):
                values = []
                for point in s["points"]:
                    if name == "physical_error":
                        status = point["plot_status"]
                        if status == "nonpositive_physical_error_rate":
                            continue
                        x, row = point["physical_error_rate"], point["per_round_comparison"]
                        if status in ("estimate", "upper_bound"):
                            visible_physical.add(x)
                        errors = point["block"]["errors"]
                    else:
                        x, row, errors = point["abort_rate"], point, point["errors"]
                    values.append((x, row["ler"], row["interval"], errors))
                has_bounds |= _rate_series(ax, values, series_style(s["identity"]), label)
            if name == "physical_error" and visible_physical:
                lo, hi = ax.get_ylim()
                if 0.5 <= log10(hi / lo) <= 2:
                    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=10))
                    ax.yaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(2, 2)))
                if len(visible_physical) <= 5:
                    points = sorted(visible_physical)
                    ax.xaxis.set_major_locator(FixedLocator(points))
                    ax.set_xticklabels([f"{v:.3g}" for v in points])
                    ax.xaxis.set_minor_formatter(NullFormatter())
                if len(visible_physical) == 1:
                    p, = visible_physical
                    ax.set_xlim(p / 1.6, p * 1.6)
            if has_bounds:
                ax.add_line(Line2D([], [], color="#555555", marker="v", linestyle="none",
                                   markerfacecolor="white", label="Zero errors, upper bound"))
            self._legend(fig, ax, code, ncols=min(2 if len(series) <= 3 else 3, len(series) + has_bounds))
            return self.export(fig, name)

    def reliability(self, series):
        from matplotlib.ticker import AutoMinorLocator, MultipleLocator

        count = len(series[0]["observables"])
        highest_endpoint = max(
            (point["interval"][1] for s in series for bins in s["observables"] for point in bins if point["shots"]),
            default=0.5,
        )
        upper = min(1.04, max(0.55, highest_endpoint + 0.035))
        columns = min(4, count)
        rows = ceil(count / columns)
        labels, code = legend_labels([s["identity"] for s in series], self.style["labels"])
        with self.figure("reliability", wide=count > 1) as (fig, axes):
            panels = fig.subplots(rows, columns, squeeze=False, sharex=True, sharey=True)
            for index, ax in enumerate(panels.flat):
                if index >= count:
                    ax.set_visible(False)
                    continue
                ax.set(xlim=(-0.02, 0.52), ylim=(-0.025, upper))
                ax.xaxis.set_major_locator(MultipleLocator(0.25))
                ax.yaxis.set_major_locator(MultipleLocator(0.25 if upper < 0.75 else 0.5))
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                ax.tick_params(which="minor", bottom=True, left=True, length=2, width=0.45)
                ax.plot([0, 0.5], [0, 0.5], color="#777777", linewidth=0.65, linestyle=":",
                        label="Perfect calibration")
                for s, label in zip(series, labels):
                    points = [p for p in s["observables"][index] if p["shots"]]
                    style = series_style(s["identity"])
                    x = [p["mean_model_implied_bit_error"] for p in points]
                    y = [p["ler"] for p in points]
                    ax.plot(x, y, **style, label=label)
                    if points:
                        lo = [p["ler"] - p["interval"][0] for p in points]
                        hi = [p["interval"][1] - p["ler"] for p in points]
                        ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=style["color"],
                                    elinewidth=0.45, capsize=1.1)
                ax.set_title(rf"Observable $\ell_{{{index}}}$", fontsize=self.formatter.fontsizes.footnotesize,
                             loc="left", pad=2)
            fig.supxlabel(axes["x"], fontsize=self.formatter.fontsizes.small)
            fig.supylabel(axes["y"], fontsize=self.formatter.fontsizes.small)
            self._legend(fig, panels[0, 0], code, ncols=min(3 if count > 1 else 2, len(series) + 1))
            return self.export(fig, "reliability")

    def check(self):
        with self.figure("physical_error") as (fig, axes):
            ax = fig.add_subplot()
            ax.set(xlabel=axes["x"], ylabel=axes["y"], xscale="log", yscale="log")
            ax.errorbar([0.002, 0.006], [0.0001, 0.001], yerr=[0.00002, 0.0002], marker="o")
            ax.legend([r"Synthetic BB code, $\llbracket 72,12,6\rrbracket$"])
            return self.export(fig, "plotting_check")


def _rate_series(ax, values, style, label):
    """Break the line at bounds or undefined estimates. Keep finite interval endpoints."""
    measured = [(x, y, interval) for x, y, interval, errors in values if y is not None and y > 0 and errors]
    ax.plot([x for x, _, _, _ in values],
            [y if y is not None and y > 0 and errors else nan for _, y, _, errors in values],
            **style, markerfacecolor="none", label=label, zorder=3)
    intervals = [(x, y, lo, hi) for x, y, (lo, hi) in measured if lo is not None and lo > 0 and hi is not None]
    if intervals:
        ax.errorbar([x for x, _, _, _ in intervals], [y for _, y, _, _ in intervals],
                    yerr=[[y - lo for _, y, lo, _ in intervals], [hi - y for _, y, _, hi in intervals]],
                    fmt="none", ecolor=style["color"], elinewidth=0.6, capsize=2.0, capthick=0.6, zorder=4)
    for x, y, (lo, hi) in measured:
        lower_defined = lo is not None and lo > 0
        upper_defined = hi is not None
        if lower_defined != upper_defined:
            bound = lo if lower_defined else hi
            ax.vlines(x, min(y, bound), max(y, bound), color=style["color"], linewidth=0.6, zorder=2)
            ax.plot(x, bound, color=style["color"], marker="_", zorder=2)
    bounds = [(x, hi) for x, y, (_, hi), errors in values if errors == 0 and y == 0 and hi is not None and hi > 0]
    if bounds:
        ax.plot(*zip(*bounds), linestyle="none", color=style["color"], marker="v", markerfacecolor="white", zorder=4)
    return bool(bounds)


def _child_main():
    request = json.load(sys.stdin)
    renderer = PublicationRenderer(Path(request["output"]), request["style"])
    artifacts = []
    for name, series in request["plots"].items():
        if name == "check":
            artifacts.extend(renderer.check())
        elif series and name == "reliability":
            artifacts.extend(renderer.reliability(series))
        elif series:
            artifacts.extend(renderer.rate_plot(name, series))
    print(json.dumps(artifacts))


if __name__ == "__main__":
    _child_main()
