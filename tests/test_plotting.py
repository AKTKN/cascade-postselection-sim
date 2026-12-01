"""Publication data and export tests. Fixture sweeps are synthetic."""

import json
from pathlib import Path
import re
from shutil import which
import subprocess

import numpy as np
import pytest
import yaml

from cascade_postselection.analysis import analyze, paper_per_qubit_round, postselection, risk
from cascade_postselection.config import CLOSED, OPEN, resolve_config
from cascade_postselection.execution import run
from cascade_postselection.plot_config import AXES, load_style, load_sweep
from cascade_postselection.plot_data import (
    abort_points, compare_per_round, legend_labels, series_style, sweep_plot_data, tex_label,
)
from cascade_postselection.plotting import _rate_series, _style_for_figure, check_plotting, render_run, render_sweep


def _fixture(root, p, *, errors=6, cutoff=432, rounds=6, noise="depspam_fm", checkpoint="C6p", basis="X",
             family="bb72", target="synthetic native memory target"):
    """Build synthetic committed summaries without shots or inference."""
    root.mkdir()
    bb = family == "bb72"
    c = {"provider": "cascade_bb72" if bb else "stim_rotated", "code": family, "basis": basis,
         "distance": 6 if bb else 3, "rounds": rounds, "noise": noise, "p": p}
    if bb:
        c["resource"] = str(root.parent / "bb72.stim")
    config = resolve_config(dict(name="synthetic", profile="synthetic", circuit=c,
                                 decoder={"checkpoint": str(root.parent / (checkpoint + ".pt"))},
                                 output={"directory": str(root)}), root)
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    state = {
        "format": 1, "stage": "run", "completed_shots": 100, "profile": "synthetic", "views": [CLOSED, OPEN],
        "circuit": {"observables": 12 if bb else 1, "target": target, "terminal_convention": "synthetic readout",
                    "decision_measurements": cutoff, "observed_detectors": [0, 1]},
        "failures": {f"{CLOSED}.block_failure": errors, f"{OPEN}.block_failure": 35},
    }
    (root / "run.json").write_text(json.dumps(state))
    selection = {f"{view}.min_abs_logit": postselection(np.arange(100), np.arange(100) < 10, [0.95], [50], 0.95)
                 for view in (CLOSED, OPEN)}
    (root / "analysis.json").write_text(json.dumps({
        "completed_shots": 100, "profile": "synthetic", "views": state["views"], "target": target,
        "confidence_level": 0.95, "curves": selection, "bit_reliability": {},
    }))
    return root


def test_default_axes_tex_safety_and_styles(tmp_path):
    style = load_style()
    for key, labels in [
        ("physical_error", {"x": "Physical Error Rate", "y": "Logical Error Rate per round"}),
        ("postselection", {"x": "abort rate", "y": "Accepted LER"}),
    ]:
        assert AXES[key] == labels
        assert _style_for_figure(style, key)[1] == labels
    assert tex_label(r"100% & $\path_{x}^#~") == r"100\% \& \$\textbackslash{}path\_\{x\}\textasciicircum{}\#\textasciitilde{}"
    assert tex_label({"latex": r"$d=13$"}) == r"$d=13$"
    first = _fixture(tmp_path / "synthetic_first", 0.003)
    second = _fixture(tmp_path / "synthetic_second", 0.0055)
    runs = [first, second]
    data = sweep_plot_data(runs, [{}])
    assert sweep_plot_data(runs[::-1], [{}]) == data
    identities = [s["identity"] for s in data["series"]]
    labels, code = legend_labels(identities, style["labels"])
    assert labels == ["Cascade, closed boundary", "Cascade, open window"]
    assert code == r"BB code, $\llbracket 72,12,6\rrbracket$"
    assert series_style(identities[0]) != series_style(identities[1])
    assert [series_style(i) for i in identities] == [series_style(i) for i in reversed(identities)][::-1]


def test_plot_yaml_validates_and_resolves_relative_paths(tmp_path):
    manuscript = tmp_path / "article.tex"
    manuscript.write_text("\\documentclass[onecolumn,11pt]{revtex4-2}\n\\begin{document}\n\\end{document}\n")
    path = tmp_path / "plot.yaml"
    path.write_text("style:\n  manuscript: article.tex\n  figures:\n    reliability: {wide: false, aspect_ratio: 0.9}\n")
    style = load_style(path)
    assert style["manuscript"] == str(manuscript)
    assert _style_for_figure(style, "reliability", wide=True)[0] == {
        "wide": False, "width_ratio": 1, "aspect_ratio": 0.9,
    }
    for invalid in ("style: {dpi: 150}", "style: {aspect_ratio: 0}", "style: {misspelled: true}",
                    "style: {labels: {cascade: {tex: Cascade}}}", "style: {manuscript: missing.tex}"):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            load_style(path)
    path.write_text("runs: [run1, run2]\noutput: figures\nselections: [{score: min_abs_logit, acceptance: 0.9}]\n")
    sweep = load_sweep(path)
    assert sweep["runs"] == [str(tmp_path / f"run{i}") for i in (1, 2)]
    assert sweep["output"] == str(tmp_path / "figures")


def test_abort_uses_realized_acceptance_ties_and_empty_sets():
    scores = np.array([0, 1, 1, 2], dtype=np.float32)
    failed = np.array([True, True, False, False])
    data = postselection(scores, failed, [0.5, 0.25], [1, 0, 3], 0.95)
    assert data["by_threshold"][-1]["ler"] is None
    assert data["by_threshold"][-1]["abort_rate"] == 1
    points = abort_points(data)
    assert [x["abort_rate"] for x in points] == [0, 0.25, 0.75]
    assert [x["shots"] for x in points] == [4, 3, 1]
    assert points[1]["requested_acceptance"] == 0.5
    assert points[1]["ler"] == pytest.approx(1 / 3)


def test_normalization_transforms_endpoints_and_both_domain_edges():
    row = risk(12, 100, 0.95)
    n, r = 12, 6
    actual = compare_per_round(row, n, r)
    def expected(block):
        return (1 - (2 * (1 - block)**(1 / n) - 1)**(1 / r)) / 2
    assert actual["ler"] == pytest.approx(expected(row["ler"]))
    assert actual["interval"] == pytest.approx([expected(x) for x in row["interval"]])
    assert compare_per_round({"ler": 0, "interval": [0, .51]}, 1, 3) == {"ler": 0, "interval": [0, None]}
    assert compare_per_round({"ler": 0.5, "interval": [.4, .6]}, 1, 3) == {
        "ler": None, "interval": [paper_per_qubit_round(.4, 1, 3), None],
    }
    assert compare_per_round(risk(0, 0), n, r) == {"ler": None, "interval": [None, None]}


def test_sweep_uses_configured_rounds_no_pooling_and_fixed_cutoff(tmp_path):
    a = _fixture(tmp_path / "synthetic_a", .0055, errors=0)
    b = _fixture(tmp_path / "synthetic_b", .003, errors=4)
    c = _fixture(tmp_path / "synthetic_c", .004, cutoff=400)
    d = _fixture(tmp_path / "synthetic_d", .006, checkpoint="C14p")
    rows = sweep_plot_data([a, b, c, d], [{}, {"score": "min_abs_logit", "threshold": 50}])
    closed, = [s for s in rows["series"] if s["identity"]["view"] == CLOSED and not s["identity"]["selection"]
               and s["identity"]["model"]["checkpoint"].endswith("/C6p.pt")]
    assert [x["physical_error_rate"] for x in closed["points"]] == [.003, .004, .0055]
    opened = [s for s in rows["series"] if s["identity"]["view"] == OPEN and not s["identity"]["selection"]]
    assert sorted(len(s["points"]) for s in opened) == [1, 1, 2]
    upper = closed["points"][-1]
    assert upper["plot_status"] == "upper_bound" and upper["block"]["errors"] == 0
    assert upper["per_round_comparison"]["interval"][1] == paper_per_qubit_round(upper["block"]["interval"][1], 12, 6)
    assert any(s["identity"]["selection"] and s["points"][0]["block"]["shots"] == 50 for s in rows["series"])
    repeat = _fixture(tmp_path / "synthetic_repeat", .003)
    with pytest.raises(ValueError, match="repeats physical error rate"):
        sweep_plot_data([a, b, repeat], [{}])
    with pytest.raises(ValueError, match="analyze with threshold"):
        sweep_plot_data([a], [{"score": "min_abs_logit", "threshold": 10}])


@pytest.mark.parametrize("changes", [{"target": "another synthetic target"},
                                      {"noise": "uniform"}, {"checkpoint": "C6"},
                                      {"family": "surface", "noise": "stim_uniform", "rounds": 3}])
def test_distinct_physical_conditions_do_not_connect(tmp_path, changes):
    a = _fixture(tmp_path / "synthetic_a", .003)
    b = _fixture(tmp_path / "synthetic_b", .006, **changes)
    got = sweep_plot_data([a, b], [{}])
    assert len(got["series"]) == 4
    assert all(len(s["points"]) == 1 for s in got["series"])


def test_same_surface_code_with_different_round_counts_stays_separate(tmp_path):
    a = _fixture(tmp_path / "synthetic_a", .003, rounds=3, family="surface", noise="stim_uniform", basis="Z")
    b = _fixture(tmp_path / "synthetic_b", .006, rounds=7, family="surface", noise="stim_uniform", basis="Z")
    series = sweep_plot_data([b, a], [{}])["series"]
    assert len(series) == 4
    assert all(len(s["points"]) == 1 for s in series)
    assert {s["identity"]["circuit"]["rounds"] for s in series} == {3, 7}
    assert {s["identity"]["code"]["d"] for s in series} == {3}


def test_bound_artist_has_no_connecting_line():
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    plotted = _rate_series(ax, [(0, .02, (.01, .04), 3), (.5, 0, (0, .015), 0), (.7, .02, (.01, None), 2)],
                          dict(color="blue", linestyle="-", marker="o"), "Cascade")
    assert plotted
    assert np.isnan(ax.lines[0].get_ydata()[1])
    upper, = [line for line in ax.lines if line.get_marker() == "v"]
    assert list(upper.get_ydata()) == [.015]
    assert upper.get_linestyle() == "None"


def _dimensions(pdf, png):
    from PIL import Image

    assert pdf.read_bytes().startswith(b"%PDF")
    with Image.open(png) as raster:
        assert raster.format == "PNG"
        pixels = raster.size
    if which("pdfinfo"):
        info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        width, height = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info).groups())
        assert pixels == pytest.approx((width * 300 / 72, height * 300 / 72), abs=1)
    else:
        width, height = (px * 72 / 300 for px in pixels)
    return width, height


def test_headless_exports_use_pgf_and_preserve_rsmf_canvas(tmp_path, make_config, monkeypatch):
    if not which("pdflatex") or not (which("pdftocairo") or which("gs")):
        pytest.skip("headless export requires a TeX installation and PDF rasterizer")
    monkeypatch.delenv("DISPLAY", raising=False)
    run_dir = run(make_config("real_tiny_run"))
    # Explicit plain text should survive actual TeX compilation, including underscores and percent signs.
    style_file = tmp_path / "custom.yaml"
    style_file.write_text("style:\n  labels:\n    cascade: 'Cascade 100% & run_1'\n")
    simulation_config = (run_dir / "config.yaml").read_bytes()
    state = (run_dir / "run.json").read_bytes()
    analyze(run_dir, plot_config=style_file)
    assert (run_dir / "config.yaml").read_bytes() == simulation_config
    assert (run_dir / "run.json").read_bytes() == state
    for stem in ("postselection", "reliability"):
        pdf, png = run_dir / f"{stem}.pdf", run_dir / f"{stem}.png"
        width, height = _dimensions(pdf, png)
        assert width == pytest.approx(3.42 * 72, abs=.01)
        assert height / width == pytest.approx(.70, abs=1e-4)
        if which("pdftotext"):
            extracted = " ".join(subprocess.check_output(["pdftotext", str(pdf), "-"], text=True).split())
            assert "Cascade 100% & run_1" in extracted
    assert len(render_run(run_dir)) == 4

    synthetic = [_fixture(tmp_path / "synthetic_a", .0055, errors=0),
                 _fixture(tmp_path / "synthetic_b", .003)]
    config = {"runs": synthetic, "selections": [{}], "style": load_style(), "output": tmp_path / "sweep"}
    paths = list(map(Path, render_sweep(config)))
    assert len(paths) == 2
    _dimensions(*paths)
    if which("pdftotext"):
        extracted = " ".join(subprocess.check_output(["pdftotext", str(paths[0]), "-"], text=True).split())
        assert "Physical Error Rate" in extracted
        assert "Logical Error Rate per round" in extracted
        assert "Zero errors, upper bound" in extracted

    manuscript = tmp_path / "article.tex"
    manuscript.write_text("\\documentclass[onecolumn,11pt]{revtex4-2}\n\\begin{document}\n\\end{document}\n")
    style_file.write_text("style:\n  manuscript: article.tex\n  wide: true\n  width_ratio: .6\n  aspect_ratio: .8\n")
    width, height = _dimensions(*map(Path, check_plotting(tmp_path / "check", load_style(style_file))))
    assert width == pytest.approx(7.08 * .6 * 72, abs=.01 if which("pdfinfo") else .25)
    assert height / width == pytest.approx(.8, abs=1e-4 if which("pdfinfo") else .002)

    monkeypatch.setenv("PATH", str(tmp_path / "no-tex-tools"))
    assert analyze(run_dir, make_plots=False)["completed_shots"] == 23
    with pytest.raises(RuntimeError, match="publication mode requires pdflatex"):
        render_run(run_dir)
