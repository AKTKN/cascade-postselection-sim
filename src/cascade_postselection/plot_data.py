"""Numerical plot data and scientific series identities derived from committed runs."""

from hashlib import blake2b
import json
from pathlib import Path

from .analysis import paper_per_qubit_round, risk
from .config import CLOSED, OPEN, load_config, require
from .execution import _read_state

COMPARISON = {
    "metric": "per-logical-qubit, per-round paper comparison",
    "assumptions": "Independent logical observables and cycles (Cascade Eq. 1)",
    "normalization": "K is the native logical-observable count and R is the configured syndrome-round count",
    "domain": "Defined for 0 <= 1 - (1 - block LER)^(1/K) < 1/2; undefined values are null",
}

_STYLES = {
    ("cascade", CLOSED): ("#0072B2", "-", "o"),
    ("cascade", OPEN): ("#D55E00", "--", "s"),
    ("mwpm", CLOSED): ("#008458", "-.", "D"),
    ("constrained_gap", CLOSED): ("#774291", ":", "^"),
    ("constrained_gap", OPEN): ("#9B6200", (0, (4, 1, 1, 1)), "P"),
}
_NOISE = {
    "depspam_fm": "fitted preparation/readout noise",
    "uniform": "uniform circuit noise",
    "surface_legacy": "legacy surface noise",
    "stim_uniform": "uniform Stim noise",
    "external": "external circuit noise",
}
_TEX = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
    "_": r"\_", "%": r"\%", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
}


def tex_label(label):
    """Escape ordinary text. A mapping with an explicit latex key opts in to TeX."""
    if isinstance(label, dict):
        return label["latex"]
    return "".join(_TEX.get(char, char) for char in label)


def _series_key(identity):
    return json.dumps(identity, sort_keys=True)


def _code(config, state):
    c = config["circuit"]
    k = state["circuit"]["observables"]
    if c["code"] == "bb72":
        require(k == 12 and c["distance"] == 6, "saved BB72 geometry must be [[72,12,6]]")
        return {"family": "bb72", "n": 72, "k": 12, "d": 6}
    return {"family": "surface", "k": k, "d": c["distance"]}


def describe_series(config, state, raw_column, selection=None):
    """Use the saved scientific context, independent of the plot display labels."""
    view, *other = raw_column.removesuffix(".block_failure").split(".")
    method = {"": "cascade", "mwpm": "mwpm", "constrained_mwpm": "constrained_gap"}.get(other[-1] if other else "")
    require((method, view) in _STYLES, f"unrecognized scientific series: {raw_column}")
    c = config["circuit"]
    model = None
    if method == "cascade":
        d = config["decoder"]
        model = {key: d[key] for key in ("checkpoint", "weights", "device", "backend", "precision")}
        if d["checkpoint"]:
            model["file"] = state.get("signature", {}).get("checkpoint_file")
        else:
            model.update({key: d[key] for key in ("H", "L", "seed")})
    context = state["circuit"]
    window = None
    if view == OPEN:
        window = {
            "policy": config["observation"]["policy"],
            "decision_measurements": context["decision_measurements"],
            "observed_detectors": context["observed_detectors"],
        }
    return {
        "method": method, "view": view, "code": _code(config, state), "profile": state["profile"],
        "circuit": {key: value for key, value in c.items() if key not in ("p", "visible_rounds")},
        "target": context["target"], "terminal_convention": context["terminal_convention"],
        "model": model, "window": window, "selection": selection or {},
        "confidence": config["analysis"]["confidence"],
    }


def series_style(identity):
    """Keep method/view colors stable and vary markers for distinct scientific conditions."""
    color, line, default_marker = _STYLES[identity["method"], identity["view"]]
    model = identity["model"]
    circuit = identity["circuit"]
    variant = [
        identity["code"], circuit["basis"], circuit["noise"], circuit["rounds"], identity["selection"],
        None if model is None else (Path(model["checkpoint"]).name if model["checkpoint"] else model["seed"]),
        identity["window"],
    ]
    number = blake2b(json.dumps(variant, sort_keys=True).encode(), digest_size=2).digest()
    markers = ("o", "D", "h") if identity["view"] == CLOSED else ("s", "^", "P")
    marker = (*markers, default_marker)[int.from_bytes(number, "little") % (len(markers) + 1)]
    return {"color": color, "linestyle": line, "marker": marker}


def _code_label(code, labels):
    family = tex_label(labels[code["family"]])
    if code["family"] == "bb72":
        n, k, d = (code[key] for key in ("n", "k", "d"))
        return rf"{family}, $\llbracket {n},{k},{d}\rrbracket$"
    return rf"{family}, $d={code['d']}$"


def _model_label(model):
    if model and model["checkpoint"]:
        path = Path(model["checkpoint"])
        if path.stem in {"C14", "C14p", "C6", "C6p"}:
            return path.stem
        if path.name == "final_ema.pt" and path.parent.name == "CS13":
            return "CS13"
    return None


def legend_labels(identities, labels):
    """Return ordered labels and a common code descriptor when the code is shared."""
    codes = [_code_label(i["code"], labels) for i in identities]
    common_code = codes[0] if codes and len(set(codes)) == 1 else None
    names = []
    for i, code in zip(identities, codes):
        view = "closed" if i["view"] == CLOSED else "open"
        label = [tex_label(labels[i["method"]]), tex_label(labels[view])]
        if not common_code:
            label.append(code)
        selection = i["selection"]
        if selection:
            score = tex_label(labels[selection["score"]])
            if "threshold" in selection:
                label.append(rf"{score} threshold {selection['threshold']:g}")
            else:
                label.append(f"{score} target acceptance {selection['acceptance']:g}")
        names.append(", ".join(label))

    # Add details only when a short label describes more than one condition.
    for label in set(names):
        indices = [j for j, name in enumerate(names) if name == label]
        if len(indices) < 2:
            continue
        group = [identities[j] for j in indices]
        descriptors = [
            [tex_label(_NOISE[i["circuit"]["noise"]]) for i in group],
            [f"{i['circuit']['basis']} memory" for i in group],
            [_model_label(i["model"]) for i in group],
            [f"{i['circuit']['rounds']} rounds" for i in group],
            [f"{i['window']['decision_measurements']} records" if i["window"] else None for i in group],
        ]
        distinct = [values for values in descriptors if len(set(values)) > 1]
        expanded = [", ".join((label, *(values[j] for values in distinct if values[j]))) for j in range(len(group))]
        for j, name in enumerate(expanded):
            collisions = [k for k, item in enumerate(expanded) if item == name]
            if len(collisions) > 1:
                name = f"{name}, condition {collisions.index(j) + 1}"
            names[indices[j]] = name
    return names, common_code


def _sort_key(series):
    i = series["identity"]
    return list(_STYLES).index((i["method"], i["view"])), _series_key(i)


def _check_summary(root, report, state, confidence):
    require(state["stage"] != "sample" and state["completed_shots"] > 0, f"{root} has no committed decoded shots")
    require(all(report.get(key) == state[key] for key in ("completed_shots", "profile", "views")) and
            report.get("target") == state["circuit"]["target"] and report.get("confidence_level") == confidence,
            f"{root}/analysis.json does not match committed data; rerun analysis")


def _score_source(name):
    if name.endswith(".min_abs_logit"):
        return name.removesuffix(".min_abs_logit") + ".block_failure"
    if name.endswith(".mwpm_gap_abs"):
        return name.removesuffix(".mwpm_gap_abs") + ".constrained_mwpm.block_failure"
    raise ValueError(f"unrecognized saved score: {name}")


def abort_points(data):
    """Display threshold and/or acceptance rows by unique realized abort rate."""
    unique = {}
    rows = data["by_acceptance"] + data["by_threshold"]
    for row in rows:
        if not row["shots"]:
            continue
        abort = 1 - row["acceptance"]
        if abort in unique:
            prev = unique[abort]
            require((prev["shots"], prev["errors"]) == (row["shots"], row["errors"]),
                    "duplicate acceptance has inconsistent accepted counts")
        else:
            unique[abort] = dict(row, abort_rate=abort)
    return [unique[abort] for abort in sorted(unique)]


def run_plot_data(root, report=None):
    config = load_config(root / "config.yaml")
    state = _read_state(root)
    if report is None:
        report = json.loads((root / "analysis.json").read_text())
    _check_summary(root, report, state, config["analysis"]["confidence"])
    postselection = [
        {"identity": describe_series(config, state, _score_source(name)), "points": abort_points(data)}
        for name, data in report["curves"].items()
    ]
    reliability = [
        {"identity": describe_series(config, state, view + ".block_failure"), "observables": values}
        for view, values in report["bit_reliability"].items()
    ]
    return {"postselection": sorted((s for s in postselection if s["points"]), key=_sort_key),
            "reliability": sorted(reliability, key=_sort_key)}


def compare_per_round(row, observables, rounds):
    """Transform estimate and interval endpoints individually on the existing domain."""
    return {
        "ler": paper_per_qubit_round(row["ler"], observables, rounds),
        "interval": [paper_per_qubit_round(value, observables, rounds) for value in row["interval"]],
    }


def _selected_rows(root, state, selection, confidence):
    report = json.loads((root / "analysis.json").read_text())
    _check_summary(root, report, state, confidence)
    key = "threshold" if "threshold" in selection else "acceptance"
    row_key = "threshold" if key == "threshold" else "requested_acceptance"
    selected = {}
    for name, data in report["curves"].items():
        if name.endswith("." + selection["score"]):
            row = next((x for x in data[f"by_{key}"] if x.get(row_key) == selection[key]), None)
            require(row is not None, f"{root}: analyze with {key} {selection[key]:g} for the saved {selection['score']} score")
            selected[_score_source(name)] = row
    require(selected, f"{root} has no saved {selection['score']} score for selection")
    return selected


def sweep_plot_data(runs, selections):
    """Group compatible points from saved outputs, preserving counts and normalization."""
    grouped = {}
    for directory in runs:
        root = Path(directory)
        state = _read_state(root)
        config = load_config(root / "config.yaml")
        shots = state["completed_shots"]
        require(state["stage"] != "sample" and shots > 0, f"{root} has no committed decoded shots")
        p = config["circuit"]["p"]
        confidence = config["analysis"]["confidence"]
        for selection in selections:
            rows = _selected_rows(root, state, selection, confidence) if selection else {
                name: risk(errors, shots, confidence) for name, errors in state["failures"].items()
                if name.endswith(".block_failure")
            }
            for column, row in rows.items():
                ident = describe_series(config, state, column, selection)
                if ident["circuit"]["provider"] == "stim_file":
                    # The external provider does not apply circuit.p to the supplied circuit.
                    ident["external_run"] = str(root)
                key = _series_key(ident)
                group = grouped.setdefault(key, {"identity": ident, "points": {}})
                require(p not in group["points"],
                        f"{root} repeats physical error rate {p:g} in a compatible series; select one run per point")
                comparison = compare_per_round(row, ident["code"]["k"], ident["circuit"]["rounds"])
                if p <= 0:
                    plotted = "nonpositive_physical_error_rate"
                elif comparison["ler"] is None:
                    plotted = "undefined_comparison"
                elif row["errors"] == 0:
                    plotted = "upper_bound" if comparison["interval"][1] is not None else "undefined_upper_bound"
                else:
                    plotted = "estimate"
                group["points"][p] = {
                    "physical_error_rate": p, "run": str(root), "attempted_shots": shots,
                    "block": row, "per_round_comparison": comparison, "plot_status": plotted,
                }
    series = [{"identity": item["identity"], "points": [v for _, v in sorted(item["points"].items())]}
              for item in grouped.values()]
    require(series, "the supplied runs have no block-error series")
    return {"comparison": COMPARISON, "series": sorted(series, key=_sort_key)}
