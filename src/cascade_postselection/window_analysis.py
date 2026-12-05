"""Freeze paired acceptance on validation and evaluate it on independent shots."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta

from .config import require
from .storage import atomic_writer, read_shard, write_json


COVERAGE = (0.5, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)


def read_run(directory, *, retain_truth=True):
    """Read bounded shards and retain only analysis columns when requested."""
    directory = Path(directory)
    manifest = json.loads((directory / "window.json").read_text())
    execution = manifest["execution"]
    shards, timings = {}, {}
    dataset = directory / manifest["dataset"]
    dataset_manifest = json.loads((dataset / "dataset.json").read_text())
    require(dataset_manifest["sample_id"] == manifest["sample_id"]
            and dataset_manifest["target_decoder"] == manifest["target_decoder"], "dataset manifest mismatch")
    paths = sorted(directory.glob("chunk-*.npz.zst"))
    require(len(paths) == (execution["shots"] + execution["chunk_size"] - 1) // execution["chunk_size"],
            "incomplete run")
    for i, path in enumerate(paths):
        values, header = read_shard(path)
        physical, data_header = read_shard(dataset / path.name)
        require(all(header[k] == data_header[k] for k in ("sample_id", "start", "stop", "seed")),
                "score and dataset rows differ")
        values.update(physical)
        residual = values["residual"]
        require(np.array_equal(residual, values["observable"] ^ values["prediction"])
                and np.array_equal(values["failure"], residual.any(axis=1)), "fixed target residual inconsistency")
        if not retain_truth:
            if "virtual.hidden" in values:
                values["virtual.mismatch"] = np.any(
                    values["virtual.hidden"] != values["detector"][:, manifest["point"]["hidden_detectors"]], axis=1)
                del values["virtual.hidden"]
            for name in ("detector", "prediction", "observable"):
                del values[name]
        start = i * execution["chunk_size"]
        stop = min(start + execution["chunk_size"], execution["shots"])
        require(path.name == f"chunk-{i:08d}.npz.zst" and header["start"] == start and header["stop"] == stop
                and header["sample_id"] == manifest["sample_id"]
                and np.array_equal(values["shot_id"], np.arange(start, stop)), "shard shot identity mismatch")
        require(not shards or shards.keys() == values.keys(), "inconsistent shard columns")
        for key, value in values.items():
            # Actual hidden/observable truth stays with the offline reader.
            shards.setdefault(key, []).append(value)
        for key, source in (("sample_seconds", data_header), ("label_seconds", data_header),
                            ("open_seconds", header), ("evaluation_seconds", header)):
            timings[key] = timings.get(key, 0.0) + source[key]
    return manifest, {name: np.concatenate(values) for name, values in shards.items()}, timings


def rank_score(score, direction):
    return score if direction == "larger" else -score


def fit_threshold(score, acceptance):
    finite = score[np.isfinite(score)]
    requested = min(acceptance * len(score), len(finite))
    if not requested:
        return {"threshold": None, "tie": 0.0, "validation_expected_accepted": 0.0}
    index = len(finite) - int(np.ceil(requested))
    threshold = float(np.partition(finite, index)[index])
    tie = (requested - np.count_nonzero(finite > threshold)) / np.count_nonzero(finite == threshold)
    return {"threshold": threshold, "tie": float(tie), "validation_expected_accepted": float(requested)}


def _feature(score, direction, name):
    if name == "cnn":
        return logit(np.clip(score, 1e-12, 1 - 1e-12))
    return -rank_score(score, direction)


def _calibrate(score, failure, direction, name):
    valid = np.isfinite(score)
    x, y = _feature(score[valid], direction, name), failure[valid].astype(float)
    if (not len(y) or y.min() == y.max()):
        return None

    def loss(theta):
        z = theta[0] + theta[1] * x
        value = np.mean(np.logaddexp(0, z) - y * z) + 1e-5 * (theta @ theta)
        residual = expit(z) - y
        gradient = np.array([residual.mean(), np.mean(residual * x)]) + 2e-5 * theta
        return value, gradient

    result = minimize(loss, np.array([logit(y.mean()), 1.0]), jac=True,
                      bounds=[(None, None), (0.0, None)], method="L-BFGS-B")
    require(result.success, f"calibration failed: {result.message}")
    return result.x.tolist()


def _freeze(validation, policy):
    manifest, rows, _ = read_run(validation, retain_truth=False)
    record = {"validation_sample_id": manifest["sample_id"], "manifest": manifest, "rules": {}, "calibration": {}}
    for name, direction in manifest["score_direction"].items():
        score = rows[f"score.{name}"]
        record["rules"][name] = [dict(fit_threshold(rank_score(score, direction), level), nominal=level)
                                 for level in COVERAGE]
        record["calibration"][name] = _calibrate(score, rows["failure"], direction, name)
    if policy.exists():
        require(record == json.loads(policy.read_text()), "policy file already belongs to different validation results")
    else:
        write_json(policy, record)
    return policy


def _random_ties(sample_id, ids):
    def draw(shot):
        key = f"window-ties-v1:{sample_id}:{int(shot)}".encode()
        return (int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") >> 11) / 2**53
    return np.fromiter(map(draw, ids), dtype=float, count=len(ids))


def select(score, spec, ties):
    threshold = spec["threshold"]
    if threshold is None:
        return np.zeros(len(score), dtype=bool)
    return np.isfinite(score) & ((score > threshold) | ((score == threshold) & (ties < spec["tie"])))


def _risk(errors, accepted):
    if accepted == 0:
        return {"ler": None, "lower95": None, "upper95": None, "upper95_one_sided": None}
    return {
        "ler": errors / accepted,
        "lower95": float(beta.ppf(.025, errors, accepted - errors + 1)) if errors else 0.0,
        "upper95": float(beta.ppf(.975, errors + 1, accepted - errors)) if errors < accepted else 1.0,
        "upper95_one_sided": float(beta.ppf(.95, errors + 1, accepted - errors)) if errors < accepted else 1.0,
    }


def _evaluate(test, policy, output):
    frozen = json.loads(policy.read_text())
    validation = frozen["manifest"]
    manifest, rows, timing = read_run(test, retain_truth=False)
    require(manifest["execution"]["seed"] != validation["execution"]["seed"],
            "test requires a distinct physical master seed")
    require(all(value == validation[key] for key, value in manifest.items() if key not in {"execution", "sample_id", "dataset"}),
            "test and validation must share physical point, target and scorers")
    failures = rows["failure"]
    report = dict(physical_shots=len(failures), failures=int(failures.sum()), physical_ler=float(failures.mean()),
                  failures_per_observable=rows["residual"].sum(axis=0).tolist(), timing=timing,
                  sample_id=manifest["sample_id"], validation_sample_id=frozen["validation_sample_id"],
                  solver_calls={key: int(value.sum()) for key, value in rows.items() if key.endswith(".calls")},
                  statuses={key: {str(int(status)): int(np.count_nonzero(values == status))
                                  for status in np.unique(values)}
                            for key, values in rows.items() if key.endswith(".status")},
                  calibration={}, curve=[], mismatches={}, disagreements={})
    for label in ("virtual", "closed"):
        key = f"{label}.forced_valid"
        if key in rows:
            report[f"{label}_valid_forced_by_observable"] = rows[key].sum(axis=0).tolist()
            report[f"{label}_converged_calls"] = int(rows[f"{label}.converged"].sum())
    if "virtual.mismatch" in rows:
        root_valid = rows.get("virtual.status", np.zeros(len(failures))) != 1
        mismatch = rows["virtual.mismatch"]
        report["mismatches"] = {
            "valid_roots": int(root_valid.sum()),
            "count": int((root_valid & mismatch).sum()),
            "mismatched_failures": int((root_valid & mismatch & failures).sum()),
            "matched_failures": int((root_valid & ~mismatch & failures).sum()),
        }
    masks = {}
    ties = _random_ties(manifest["sample_id"], rows["shot_id"])
    for name, direction in manifest["score_direction"].items():
        score = rows[f"score.{name}"]
        valid = np.isfinite(score)
        safe = rank_score(score, direction)
        calibration = frozen["calibration"][name]
        if calibration is not None and valid.any():
            intercept, slope = calibration
            z = intercept + slope * _feature(score[valid], direction, name)
            y = failures[valid]
            report["calibration"][name] = {"scored": int(valid.sum()), "brier": float(np.mean((expit(z) - y)**2)),
                                          "nll": float(np.mean(np.logaddexp(0, z) - y * z))}
        for spec in frozen["rules"][name]:
            accepted = select(safe, spec, ties)
            total, errors = int(accepted.sum()), int((accepted & failures).sum())
            report["curve"].append(dict(scorer=name, nominal=spec["nominal"], accepted=total,
                                        errors=errors, acceptance=total / len(failures),
                                        valid_scores=int(valid.sum()), **_risk(errors, total)))
            if spec["nominal"] == .8:
                masks[name] = accepted
    report["normalized_risk_auc"] = {}
    for name in manifest["score_direction"]:
        curve = [row for row in report["curve"] if row["scorer"] == name and .7 <= row["nominal"] <= .95]
        if report["physical_ler"] and all(row["ler"] is not None for row in curve):
            levels = [row["nominal"] for row in curve]
            risk = np.array([row["ler"] for row in curve])
            integral = np.diff(levels) @ ((risk[:-1] + risk[1:]) / 2)
            report["normalized_risk_auc"][name] = float(integral / ((levels[-1] - levels[0]) * report["physical_ler"]))
        else:
            report["normalized_risk_auc"][name] = None
    if "closed_gap" in masks:
        closed = masks["closed_gap"]
        for name, accepted in masks.items():
            if name != "closed_gap":
                report["disagreements"][name] = {
                    "accepted_only_by_scorer": int((accepted & ~closed).sum()),
                    "failures_only_accepted_by_scorer": int((accepted & ~closed & failures).sum()),
                    "accepted_only_by_closed_gap": int((~accepted & closed).sum()),
                    "failures_only_accepted_by_closed_gap": int((~accepted & closed & failures).sum()),
                }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "evaluation.json", report)
    with atomic_writer(output / "risk_coverage.csv") as stream:
        import io

        wrapper = io.TextIOWrapper(stream, newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(wrapper, fieldnames=list(report["curve"][0]))
        csv_writer.writeheader()
        csv_writer.writerows(report["curve"])
        wrapper.flush()
        wrapper.detach()
    _plot(report, output)
    return output / "evaluation.json"


def _plot(report, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.5, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for label in dict.fromkeys(row["scorer"] for row in report["curve"]):
        rows = [row for row in report["curve"] if row["scorer"] == label and row["ler"] is not None]
        if rows:
            x, y = [row["acceptance"] for row in rows], [row["ler"] for row in rows]
            interval = ([max(0.0, row["ler"] - row["lower95"]) for row in rows],
                        [max(0.0, row["upper95"] - row["ler"]) for row in rows])
            ax.errorbar(x, y, yerr=interval, marker="o", markersize=3, capsize=2, label=label)
    ax.set(xlabel="Realized test acceptance", ylabel="Accepted block logical error rate", xlim=(0, 1.025))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small")
    for fmt in ("png", "pdf"):
        with atomic_writer(output / f"risk_coverage.{fmt}") as stream:
            fig.savefig(stream, format=fmt, dpi=160)



def dispatch(args):
    if args.command == "freeze-window":
        return _freeze(args.directory, args.policy)
    return _evaluate(args.directory, args.policy, args.output)
