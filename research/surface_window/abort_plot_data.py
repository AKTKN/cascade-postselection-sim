"""Build the plotting CSV from the frozen scores on paired evaluation shots."""
import csv
import json

import numpy as np

from data import OUT, point_dir
from evaluate import resample
from metrics import Policy
from select_model import scores, write_csv

PERCENT = np.arange(100)
ACCEPT = 1 - PERCENT / 100
REPLICATES = 2000
MIN_CASES_FOR_INTERVAL = 20


def sample(d, length, cohort, freeze):
    directory = point_dir(d, length)
    scores_by_method = {}
    labels, weights, strata = [], [], []
    offset = 0
    splits = ("archive_caliper",) if cohort == "archive" else ("audit", "confirm")
    for split in splits:
        with np.load(directory / f"{split}.npz") as arrays:
            y = arrays["y"].astype(bool)
            weight = arrays["weight"]
            shots = int(arrays["shots"])
            if cohort == "archive":
                with np.load(directory / "archive_candidate.npz") as candidate:
                    selected = {freeze["winner"]: candidate["z"]}
                selected.update({key: arrays[key] for key in ("virtual", "closed", "caliper")})
            else:
                available = scores(d, length, split, freeze["tag"])
                selected = {key: available[key] for key in (freeze["winner"], "virtual", "closed")}
        assert np.isclose(weight.sum(), shots) and np.all(weight[y] == 1)
        for method, values in selected.items():
            assert len(values) == len(y) and np.isfinite(values).all()
            scores_by_method.setdefault(method, []).append(values)
        labels.append(y)
        weights.append(weight)
        strata.append((offset + np.flatnonzero(y), offset + np.flatnonzero(~y), shots))
        offset += len(y)
    policies = {method: Policy(np.concatenate(parts)) for method, parts in scores_by_method.items()}
    return np.concatenate(labels), np.concatenate(weights), strata, policies


def curve(policy, weight, failure_weight):
    # Each knot ends a complete equal-score group. Interpolation accepts the same
    # fraction of cases and controls in the boundary tie, as in Policy.ranked.
    mass = np.r_[0., np.cumsum(weight[policy.order])[policy.last]]
    cases = np.r_[0., np.cumsum(failure_weight[policy.order])[policy.last]]
    accepted = ACCEPT * mass[-1]
    failures = np.interp(accepted, mass, cases)
    return failures / accepted, failures


def summarize_point(d, length, cohort, freeze):
    y, weight, strata, policies = sample(d, length, cohort, freeze)
    total = sum(n for _, _, n in strata)
    rng = np.random.default_rng([1205650, d, length] if cohort == "audit" else [1205688, length])
    boot = {method: np.empty((REPLICATES, len(PERCENT))) for method in policies}
    sampled = np.empty_like(weight, dtype=float)
    for b in range(REPLICATES):
        resample(strata, rng, sampled)
        failures = y * sampled
        for method, policy in policies.items():
            boot[method][b] = curve(policy, sampled, failures)[0]
    rows = []
    for method, policy in policies.items():
        risk, count = curve(policy, weight, y * weight)
        assert np.all(np.diff(count) <= 1e-8)
        assert np.isclose(risk[0], y.sum() / total)
        low, high = np.quantile(boot[method], [.025, .975], axis=0, method="inverted_cdf")
        for i in PERCENT:
            interval = count[i] >= MIN_CASES_FOR_INTERVAL
            rows.append(dict(cohort=cohort, d=d, L=length, method=method, physical_shots=total,
                total_failures=int(y.sum()), retained_rows=len(y), abort_rate=i / 100,
                coverage=ACCEPT[i], weighted_accepted_shots=ACCEPT[i]*total,
                accepted_failures=count[i], post_selected_ler=risk[i],
                ci95_lower=low[i] if interval else "", ci95_upper=high[i] if interval else ""))
    return rows


def verify_published(rows, freeze):
    calculated = {(r["cohort"], r["d"], r["L"], r["method"], round(100*r["abort_rate"])): r for r in rows}
    matches = 0
    for cohort, filename in (("audit", "risk_coverage.csv"), ("archive", "archived_paired.csv")):
        with (OUT/filename).open() as f:
            for old in csv.DictReader(f):
                method = freeze["winner"] if old["method"] == "frozen_candidate" else old["method"]
                key = cohort, int(old["d"]), int(old["L"]), method, round(100*(1-float(old["coverage"])))
                if key in calculated:
                    new = calculated[key]
                    np.testing.assert_allclose([new["post_selected_ler"], new["accepted_failures"]],
                                               [float(old["risk"]), float(old["accepted_failures"])],
                                               rtol=1e-9, atol=1e-12)
                    matches += 1
    assert matches == 270
    return matches


if __name__ == "__main__":
    freeze = json.loads((OUT/"freeze.json").read_text())
    rows = []
    for distance, lengths in ((11, (4, 6, 11)), (15, (5, 8, 15))):
        for length in lengths:
            for cohort in (("audit", "archive") if distance == 11 else ("audit",)):
                rows.extend(summarize_point(distance, length, cohort, freeze))
                print(distance, length, cohort, flush=True)
    matches = verify_published(rows, freeze)
    dest = OUT/"abort-rate-figures"
    dest.mkdir(exist_ok=True)
    write_csv(dest/"post_selection_by_abort_rate.csv", rows)
    print(f"{len(rows)} data points, {matches} prior estimates verified")
