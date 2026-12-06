"""Paired evaluation of prespecified conditional-chain augmentation and baselines."""

import json
import numpy as np
from boost import CatBoostClassifier
from evaluate import resample
from metrics import Policy, area
from select_model import write_csv
from rare_positive import DOC, WORK, TRAIN_SEEDS, TEST_SEED
from rare_training import WORK as STRIP_WORK, TEST_SEED as PREVIOUS_TEST_SEED

MODES = ("initial", "duplicate", "chain", "iid_cost", "iid_next")


def stats(policy, w, y):
    r, k, *_ = policy.ranked(w, w * y)
    return np.array([area(r, (w @ y) / w.sum()), r[3], k[3]])


def run(path, cohort):
    with np.load(path) as f:
        n = int(f["n"] if "n" in f else f["shots"])
        x, y = f["x"], f["y"]
    w = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    out = []
    models = {k: [] for k in MODES}
    for seed in TRAIN_SEEDS:
        receipt = json.loads((DOC / f"train_{seed}.json").read_text())
        before = receipt["iid_selected"]
        after = min((r["n"] for r in receipt["iid"] if r["n"] > before), default=before)
        for label in MODES:
            tag = label
            if tag in ("iid_cost", "iid_next"):
                nn = before if tag == "iid_cost" else after
                tag = f"iid_{nn}" if nn else "initial"
            model = CatBoostClassifier()
            model.load_model(str(WORK / f"{seed}_{tag}.cbm"))
            z = model.predict(x, prediction_type="RawFormulaVal", thread_count=1)
            p = Policy(z)
            v = stats(p, w, y)
            models[label].append(p)
            out.append(
                dict(
                    cohort=cohort,
                    training_seed=seed,
                    method=label,
                    checkpoint=tag,
                    eval_shots=n,
                    eval_failures=int(y.sum()),
                    nAURC=v[0],
                    LER80=v[1],
                    failures80=v[2],
                )
            )
    # Dependence between methods is retained. The intervals are conditional on
    # these trained models; the three independent training seeds are listed.
    rng = np.random.default_rng(965489 if cohort == "new" else 965503)
    strata = [(np.flatnonzero(y), np.flatnonzero(~y), n)]
    bw = np.empty_like(w)
    totals = {k: np.empty((1500, 2)) for k in MODES}
    for b in range(1500):
        resample(strata, rng, bw)
        for k in MODES:
            totals[k][b] = np.mean([stats(p, bw, y)[:2] for p in models[k]], axis=0)
    comparisons = []
    for k in MODES:
        if k == "chain":
            continue
        delta = totals["chain"] - totals[k]
        lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
        for j, metric in enumerate(("nAURC", "LER80")):
            avg = {
                l: float(np.mean([r[metric] for r in out if r["method"] == l]))
                for l in ("chain", k)
            }
            comparisons.append(
                dict(
                    cohort=cohort,
                    reference=k,
                    metric=metric,
                    delta=avg["chain"] - avg[k],
                    bound_low95=lo[j],
                    bound_high95=hi[j],
                    replicates=len(delta),
                )
            )
    print(
        cohort,
        [
            (
                k,
                np.mean([r["nAURC"] for r in out if r["method"] == k]),
                np.mean([r["LER80"] for r in out if r["method"] == k]),
            )
            for k in MODES
        ],
        flush=True,
    )
    return out, comparisons


if __name__ == "__main__":
    cohorts = [
        (WORK / f"test_{TEST_SEED}.npz", "new"),
        (STRIP_WORK / f"d11_L4_test_{PREVIOUS_TEST_SEED}_2000000.npz", "previous"),
    ]
    rows, comparisons = [], []
    for path, name in cohorts:
        a, b = run(path, name)
        rows.extend(a)
        comparisons.extend(b)
    write_csv(DOC / "test.csv", rows)
    write_csv(DOC / "comparisons.csv", comparisons)
