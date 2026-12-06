"""Evaluate the frozen ranking on independent and archived paired shots."""

import argparse
import json

import numpy as np

from abort_plot_data import ACCEPT, PERCENT, curve
from data import POINTS, point_dir, load_prepared
from evaluate import ci, ratio, resample
from hidden_mixture import WORK
from metrics import GRID, Policy, area
from mixture_selection import frozen_rule
from select_model import write_csv
from window_cut import Cut, NativeGraph


def closed_scores(d, length, packed):
    point = load_prepared(point_dir(d, length) / "point")
    graph = NativeGraph(point.circuit.detector_error_model(decompose_errors=True))
    cut = Cut(
        graph,
        np.arange(graph.n),
        np.ones(graph.n, bool),
        np.ones(len(graph.left), bool),
    )
    result = []
    for start in range(0, len(packed), 128):
        full = np.unpackbits(
            packed[start : start + 128], axis=1, count=graph.n, bitorder="little"
        )
        c = cut.class_costs(full)
        result.append(-np.abs(c[:, 0] - c[:, 1]))
    return np.concatenate(result)


def evaluate(d, length, cohort, rule, secondary, replicates=2000):
    stem = f"d{d}_L{length}"
    zpath = WORK / f"{stem}_{cohort}_online.npz"
    path = (
        WORK / f"{stem}_fresh.npz"
        if cohort == "fresh"
        else point_dir(d, length) / "archive_caliper.npz"
    )
    with np.load(path) as sample, np.load(zpath) as online:
        y, w, shots = sample["y"].astype(bool), sample["weight"], int(sample["shots"])
        baseline, x = online["baseline"], online["features"]
        if cohort == "fresh":
            z = {
                "closed": closed_scores(d, length, sample["packed"]),
                "virtual": -x[:, 3],
            }
        else:
            z = {
                "closed": -np.abs(sample["closed"]),
                "caliper": sample["caliper"],
                "virtual": sample["virtual"],
            }
            np.testing.assert_allclose(-x[:, 3], z["virtual"], rtol=1e-5, atol=5e-5)
        z.update(proposed=rule(baseline, x), baseline=baseline)
        if cohort == "fresh":
            z.update({key: model(baseline, x) for key, model in secondary.items()})
    if len(x) != len(y) or not np.allclose(w.sum(), shots) or not np.all(w[y] == 1):
        raise ValueError("cohort weight or alignment mismatch")
    policies = {key: Policy(v) for key, v in z.items()}
    prior = y.sum() / shots
    stats = {}
    curves = []
    strata = [(np.flatnonzero(y), np.flatnonzero(~y), shots)]
    boot = {key: np.empty((replicates, 100)) for key in z}
    idx = np.rint(100 * (1 - GRID)).astype(int)
    areas = {key: np.empty(replicates) for key in z}
    rng = np.random.default_rng([851927, d, length, int(cohort == "archive")])
    bw = np.empty_like(w, dtype=float)
    for b in range(replicates):
        resample(strata, rng, bw)
        by = bw * y
        for key, pol in policies.items():
            risk = curve(pol, bw, by)[0]
            boot[key][b] = risk
            areas[key][b] = area(risk[idx], by.sum() / shots)
    for key, pol in policies.items():
        r, counts = curve(pol, w, y * w)
        bounds = np.quantile(boot[key], [0.025, 0.975], axis=0, method="inverted_cdf")
        st = dict(
            d=d,
            L=length,
            cohort=cohort,
            method=key,
            physical_shots=shots,
            total_failures=int(y.sum()),
            risk80=r[20],
            errors80=counts[20],
            normalized_area=area(r[idx], prior),
        )
        stats[key] = st
        for j in PERCENT:
            curves.append(
                dict(
                    d=d,
                    L=length,
                    cohort=cohort,
                    method=key,
                    physical_shots=shots,
                    total_failures=int(y.sum()),
                    retained_rows=len(y),
                    abort_rate=j / 100,
                    coverage=ACCEPT[j],
                    accepted_failures=counts[j],
                    post_selected_ler=r[j],
                    ci95_lower=bounds[0, j] if counts[j] >= 20 else "",
                    ci95_upper=bounds[1, j] if counts[j] >= 20 else "",
                )
            )
    if cohort == "fresh":
        # Same bootstrap index gives an independent resample at each geometry.
        # Averaging those paired draws supports uncertainty on the nine-point mean.
        np.savez_compressed(
            WORK / f"{stem}_fresh_boot.npz",
            **{key: np.column_stack([boot[key][:, 20], areas[key]]) for key in z},
        )
    for key, st in stats.items():
        ratio_ler = ci(ratio(boot[key][:, 20], boot["closed"][:, 20]), 0.95)
        ratio_area = ci(ratio(areas[key], areas["closed"]), 0.95)
        delta = boot[key][:, 20] - boot["closed"][:, 20]
        st.update(
            delta_closed_low95=ci(delta, 0.025),
            delta_closed_high95=ci(delta, 0.975),
            risk_ratio_upper95=ratio_ler,
            area_ratio_upper95=ratio_area,
            equivalent=bool(
                min(st["errors80"], stats["closed"]["errors80"]) >= 20
                and max(ratio_ler, ratio_area) <= 1.1
            ),
        )
    return list(stats.values()), curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("fresh", "archive"))
    args = parser.parse_args()
    rule = frozen_rule()
    registered = json.loads((WORK / "mixture_freeze.json").read_text())["registered"]
    secondary = (
        {key: frozen_rule(key) for key in registered if key != "baseline"}
        if args.cohort == "fresh"
        else {}
    )
    stats, curves = [], []
    for d, length in POINTS:
        if args.cohort == "archive" and d != 11:
            continue
        s, c = evaluate(d, length, args.cohort, rule, secondary)
        stats.extend(s)
        curves.extend(c)
        print(d, length, args.cohort, flush=True)
    write_csv(WORK / f"{args.cohort}_metrics.csv", stats)
    write_csv(WORK / f"{args.cohort}_curves.csv", curves)


if __name__ == "__main__":
    main()
