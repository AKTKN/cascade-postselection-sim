"""Validated display-only YAML settings for publication figures."""

from math import isfinite
from pathlib import Path

import yaml

from .config import require

AXES = {
    "physical_error": {"x": "Physical Error Rate", "y": "Logical Error Rate per round"},
    "postselection": {"x": "abort rate", "y": "Accepted LER"},
    "reliability": {"x": "Model-implied bit error probability", "y": "Observed bit error rate"},
}

LABELS = {
    "cascade": "Cascade",
    "mwpm": "MWPM",
    "constrained_gap": "Constrained matching gap",
    "closed": "closed boundary",
    "open": "open window",
    "bb72": "BB code",
    "surface": "Surface code",
    "min_abs_logit": {"latex": r"$\min_j|\ell_j|$"},
    "mwpm_gap_abs": {"latex": r"$|W_1-W_0|$"},
}
SCORES = ("min_abs_logit", "mwpm_gap_abs")


def _mapping(values, fields, context):
    require(isinstance(values, dict), f"{context} must be a mapping")
    for key in values:
        require(isinstance(key, str) and key in fields, f"unknown {context} key: {key!r}")
    return values


def _text(value):
    return isinstance(value, str) and value.strip() and "\n" not in value and "\r" not in value


def _label(value, context):
    if not _text(value):
        require(isinstance(value, dict) and set(value) == {"latex"} and _text(value["latex"]),
                f"{context} must be text or a mapping with an explicit latex string")
    return value


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _size(values, name):
    if "wide" in values:
        require(type(values["wide"]) is bool, f"{name}.wide must be a boolean")
    if "width_ratio" in values:
        width = values["width_ratio"]
        require(_finite(width) and 0 < width <= 1, f"{name}.width_ratio must be in (0, 1]")
    if "aspect_ratio" in values:
        aspect = values["aspect_ratio"]
        require(_finite(aspect) and aspect > 0, f"{name}.aspect_ratio must be positive")
    return values


def _path(value, base, label):
    require(_text(value), f"{label} must be a nonempty path")
    return str((base / Path(value).expanduser()).resolve())


def resolve_style(source, base):
    """Resolve an analysis style mapping independently of any simulation YAML."""
    sizes = ("wide", "width_ratio", "aspect_ratio")
    source = _mapping(source, (*sizes, "document_class", "manuscript", "preamble", "dpi", "figures", "labels"),
                      "style")
    _size(source, "style")
    require(not {"document_class", "manuscript"} <= source.keys(),
            "style uses either document_class or manuscript")
    document_class = source.get("document_class", r"\documentclass[twocolumn,10pt]{revtex4-2}")
    require(_text(document_class) and document_class.startswith(r"\documentclass"),
            "style.document_class must be a LaTeX documentclass declaration")
    manuscript = _path(source["manuscript"], base, "style.manuscript") if "manuscript" in source else None
    if manuscript:
        require(Path(manuscript).suffix == ".tex" and Path(manuscript).is_file(),
                f"style.manuscript must be an existing .tex file: {manuscript}")
    preamble = source.get("preamble", "")
    require(isinstance(preamble, str), "style.preamble must be LaTeX text")
    dpi = source.get("dpi", 300)
    require(type(dpi) is int and dpi >= 300, "style.dpi must be an integer of at least 300")
    figures = _mapping(source.get("figures", {}), AXES, "style.figures")
    used_figures = {}
    for key, values in figures.items():
        where = f"style.figures.{key}"
        _size(_mapping(values, (*sizes, "axes"), where), where)
        axes = _mapping(values.get("axes", {}), ("x", "y"), f"{where}.axes")
        used_figures[key] = {**values, "axes": {axis: _label(label, where) for axis, label in axes.items()}}
    labels = _mapping(source.get("labels", {}), LABELS, "style.labels")
    labels = {key: _label(label, f"style.labels.{key}") for key, label in labels.items()}
    return {
        "document_class": document_class, "manuscript": manuscript, "preamble": preamble, "dpi": dpi,
        "wide": source.get("wide"), "width_ratio": source.get("width_ratio", 1.0),
        "aspect_ratio": source.get("aspect_ratio", 0.70), "figures": used_figures,
        "labels": {**LABELS, **labels},
    }


def _read(path):
    path = Path(path).resolve()
    with path.open() as stream:
        return path, yaml.safe_load(stream)


def load_style(path=None):
    if path is None:
        return resolve_style({}, Path.cwd())
    path, source = _read(path)
    source = _mapping(source, ("style",), "plot configuration")
    return resolve_style(source.get("style", {}), path.parent)


def load_sweep(path):
    path, source = _read(path)
    source = _mapping(source, ("style", "runs", "output", "selections"), "sweep configuration")
    directories = source.get("runs")
    require(isinstance(directories, list) and directories, "sweep.runs must be a nonempty list of run paths")
    runs = [_path(item, path.parent, "sweep run") for item in directories]
    require(len(set(runs)) == len(runs), "sweep.runs contains a duplicate path")
    selections = source.get("selections", [{}])
    require(isinstance(selections, list) and selections, "sweep.selections must be a nonempty list")
    normalized = []
    for choice in selections:
        choice = _mapping(choice, ("score", "threshold", "acceptance"), "sweep selection")
        if choice:
            require(set(choice) in ({"score", "threshold"}, {"score", "acceptance"}) and choice["score"] in SCORES,
                    "selection requires a known score and either threshold or acceptance")
            if "threshold" in choice:
                require(_finite(choice["threshold"]), "selection.threshold must be finite")
            else:
                require(_finite(choice["acceptance"]) and 0 < choice["acceptance"] <= 1,
                        "selection.acceptance must be in (0, 1]")
        require(choice not in normalized, "sweep.selections contains a duplicate")
        normalized.append(choice)
    return {"runs": runs, "output": _path(source.get("output"), path.parent, "sweep.output"),
            "selections": normalized, "style": resolve_style(source.get("style", {}), path.parent)}
