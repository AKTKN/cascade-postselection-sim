"""Analysis of saved labels, predictions, and soft outputs."""

from math import ceil, expm1, log1p
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest, spearmanr

from .config import CLOSED, OPEN, load_config, require
from .execution import _paths, _read_state
from .storage import atomic_writer, read_shard, write_json


def risk(errors, shots, confidence=0.95):
    """Exact two-sided Clopper–Pearson interval for the observed failure fraction."""
    errors, shots = int(errors), int(shots)
    if shots == 0:
        return {"errors": 0, "shots": 0, "ler": None, "interval": [None, None]}
    alpha = (1 - confidence) / 2
    lo = float(beta.ppf(alpha, errors, shots - errors + 1)) if errors else 0.0
    hi = float(beta.ppf(1 - alpha, errors + 1, shots - errors)) if errors < shots else 1.0
    return dict(errors=errors, shots=shots, ler=errors / shots, interval=[lo, hi])


def paper_per_qubit_round(block_rate, observables, rounds):
    """Cascade Eq. (1), under its independent-logical/cycle conversion."""
    if block_rate is None or block_rate == 1:
        return None
    flip = -np.expm1(log1p(-block_rate) / observables)
    if flip >= 0.5:
        return None
    return -expm1(log1p(-2 * flip) / rounds) / 2


def postselection(scores, failures, acceptance, thresholds, confidence):
    """Retain all ties at the cutoff and report realized acceptance."""
    order = np.argsort(scores)
    scores, failures = scores[order], failures[order]
    n = len(scores)
    errors = np.r_[0, np.cumsum(failures, dtype=np.int64)]

    def point(threshold, requested=None):
        lo = int(np.searchsorted(scores, threshold, side="left"))
        accepted = n - lo
        row = risk(errors[n] - errors[lo], accepted, confidence)
        row.update(threshold=float(threshold), acceptance=accepted / n,
                   relative_retry_cost=n / accepted if accepted else None)
        if requested is not None:
            row["requested_acceptance"] = requested
        return row

    grid = [point(scores[n - ceil(fraction * n)], fraction) for fraction in acceptance]
    return {"by_acceptance": grid, "by_threshold": [point(t) for t in thresholds]}


def _reliability(logits, failures, values):
    tail = np.exp(-np.abs(logits.astype(np.float64)))
    probability = tail / (1 + tail)
    bin_ids = np.minimum((probability * 20).astype(int), 9)
    for j in range(logits.shape[1]):
        bucket = bin_ids[:, j]
        values[j, :, 0] += np.bincount(bucket, minlength=10)
        values[j, :, 1] += np.bincount(bucket, weights=failures[:, j], minlength=10)
        values[j, :, 2] += np.bincount(bucket, weights=probability[:, j], minlength=10)


def _reliability_rows(raw, confidence):
    return [[{
        **risk(errors, n, confidence), "bin": [i / 20, (i + 1) / 20],
        "mean_model_implied_bit_error": total / n if n else None,
    } for i, (n, errors, total) in enumerate(bins)] for bins in raw]


def _figures(root, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if report["curves"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, data in report["curves"].items():
            points = sorted(data["by_acceptance"], key=lambda p: p["acceptance"])
            if not points:
                continue
            y = [p["ler"] if p["errors"] else p["interval"][1] for p in points]
            line, = ax.plot([p["acceptance"] for p in points], y, label=name)
            zeros = [(p["acceptance"], value) for p, value in zip(points, y) if p["errors"] == 0]
            if zeros:
                ax.scatter(*zip(*zeros), marker="v", color=line.get_color())
        ax.set(xlabel="Realized acceptance", ylabel="Accepted block LER", yscale="log",
               title="Post-selection (triangles show upper bounds for zero errors)")
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7)
        fig.tight_layout()
        with atomic_writer(root / "postselection.png") as stream:
            fig.savefig(stream, format="png", dpi=140)
        plt.close(fig)
    if report["bit_reliability"]:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot([0, 0.5], [0, 0.5], color="grey", linestyle="--")
        for view, observables in report["bit_reliability"].items():
            for i, bins in enumerate(observables):
                populated = [x for x in bins if x["shots"]]
                ax.plot([x["mean_model_implied_bit_error"] for x in populated],
                        [x["ler"] for x in populated], "o-", markersize=3,
                        alpha=0.65, label=view if i == 0 else None,
                        color="tab:blue" if view == CLOSED else "tab:orange")
        ax.legend(fontsize=8)
        ax.set(xlabel="Mean model-implied bit error probability", ylabel="Observed bit error rate",
               title="Reliability by observable")
        fig.tight_layout()
        with atomic_writer(root / "reliability.png") as stream:
            fig.savefig(stream, format="png", dpi=140)
        plt.close(fig)


def analyze(directory, *, acceptance=None, thresholds=None, make_plots=True):
    """Read saved shards and produce risk, paired, score, and reliability summaries."""
    root = Path(directory)
    state = _read_state(root)
    config = load_config(root / "config.yaml")
    paths = _paths(root)[:state["completed_shards"]]
    require(state["stage"] != "sample" and paths, "analysis requires committed decoded shards")
    confidence = config["analysis"]["confidence"]
    acceptance = config["analysis"]["acceptance"] if acceptance is None else list(acceptance)
    thresholds = config["analysis"]["thresholds"] if thresholds is None else list(thresholds)
    require(all(np.isfinite(x) and 0 < x <= 1 for x in acceptance) and all(np.isfinite(t) for t in thresholds),
            "acceptance values must be in (0, 1] and thresholds must be finite")
    shots = state["completed_shots"]
    observables = state["circuit"]["observables"]
    paired = np.zeros((2, 2), dtype=np.int64)
    comparisons = CLOSED in state["views"] and OPEN in state["views"]
    reliability = {view: np.zeros((observables, 10, 3)) for view in state["views"]}
    score_data = {}
    logit_difference = np.zeros(observables)
    prediction_disagreement = np.zeros(observables, dtype=np.int64)
    offset = 0
    for path in paths:
        columns, meta = read_shard(path)
        require(meta["start"] == offset, "analysis found a noncontiguous shard")
        stop = meta["stop"]
        for view in state["views"]:
            _reliability(columns[f"{view}.logical_logits"], columns[f"{view}.observable_failures"], reliability[view])
        if comparisons:
            closed = columns[f"{CLOSED}.block_failure"].astype(np.intp)
            opened = columns[f"{OPEN}.block_failure"].astype(np.intp)
            paired += np.bincount(closed * 2 + opened, minlength=4).reshape(2, 2)
            a, b = (columns[f"{view}.logical_logits"].astype(np.float64) for view in (CLOSED, OPEN))
            logit_difference += np.abs(a - b).sum(axis=0)
            prediction_disagreement += ((a > 0) != (b > 0)).sum(axis=0)
        for name, values in columns.items():
            if name.endswith(".min_abs_logit"):
                base = name.removesuffix(".min_abs_logit")
            elif name.endswith(".mwpm_gap_abs"):
                base = name.removesuffix(".mwpm_gap_abs") + ".constrained_mwpm"
            else:
                continue
            if name not in score_data:
                score_data[name] = (np.empty(shots, dtype=values.dtype), np.empty(shots, dtype=bool))
            disk_scores, disk_failures = score_data[name]
            disk_scores[offset:stop] = values
            disk_failures[offset:stop] = columns[f"{base}.block_failure"]
        offset = stop
    require(offset == shots, "analysis row count differs from the run summary")
    raw = {}
    rounds = config["circuit"]["rounds"]
    for name, errors in state["failures"].items():
        if name.endswith(".block_failure"):
            row = risk(errors, shots, confidence)
            row["paper_per_qubit_per_round_comparison"] = paper_per_qubit_round(row["ler"], observables, rounds)
            raw[name] = row
        else:
            raw[name] = [risk(n, shots, confidence) for n in errors]
    curves, distributions = {}, {}
    for name, (scores, failures) in score_data.items():
        curves[name] = postselection(scores, failures, acceptance, thresholds, confidence)
        for rows in curves[name].values():
            for row in rows:
                row["paper_per_qubit_per_round_comparison"] = paper_per_qubit_round(row["ler"], observables, rounds)
        quantiles = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
        distributions[name] = {"quantiles": quantiles}
        for label, values in (("all", scores), ("pass", scores[~failures]), ("fail", scores[failures])):
            distributions[name][label] = np.quantile(values, quantiles).tolist() if len(values) else []
    report = {
        "completed_shots": shots, "configured_shots": config["execution"]["shots"],
        "profile": state["profile"], "target": state["circuit"]["target"], "views": state["views"],
        "confidence_level": confidence, "raw": raw, "curves": curves, "score_distributions": distributions,
        "bit_reliability": {view: _reliability_rows(data, confidence) for view, data in reliability.items()},
        "timing": state["timing"], "unsupported_scores": state["unsupported_scores"],
    }
    if comparisons:
        closed_only, open_only = int(paired[1, 0]), int(paired[0, 1])
        discordant = closed_only + open_only
        rank_inputs = [score_data.get(f"{view}.min_abs_logit") for view in (CLOSED, OPEN)]
        rank_correlation = None
        if all(item is not None and np.ptp(item[0]) > 0 for item in rank_inputs):
            rank_correlation = float(spearmanr(*(item[0] for item in rank_inputs)).statistic)
        report["paired_closed_open"] = dict(
            neither_failure=int(paired[0, 0]), both_fail=int(paired[1, 1]),
            closed_only_failure=closed_only, open_only_failure=open_only,
            open_minus_closed_block_ler=(open_only - closed_only) / shots,
            mcnemar_exact_pvalue=binomtest(open_only, discordant).pvalue if discordant else 1.0,
            mean_absolute_logit_change=(logit_difference / shots).tolist(),
            prediction_disagreement_count=prediction_disagreement.tolist(),
            min_abs_logit_spearman=rank_correlation,
        )
    write_json(root / "analysis.json", report)
    if make_plots:
        _figures(root, report)
    return report
