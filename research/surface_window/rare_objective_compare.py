"""Paired geometry-averaged comparison with matched supervised estimators."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from data import POINTS, point_dir
from evaluate import resample
from hidden_mixture import WORK
from learn_mixture import arrays, predict
from metrics import Policy, area
from rare_objective import DEST, STAGES, load_primary, make_candidate
from rare_objective_crossfit import load_crossfit, risk
from select_model import scores

REPORT = Path("docs/research/rare_learning/objective")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify():
    from rare_objective import load_continuation

    rng = np.random.default_rng(83169077)
    replicates = 1000
    out = []
    for fraction in (0.50, 0.25):
        pilot, steps = load_continuation(fraction)
        crossfit = load_crossfit() if fraction == 0.5 else None
        full = load_primary(WORK / f"scale_{int(2000 * fraction)}_0.cbm")
        for split in ("select", "cal"):
            num = 4 if crossfit else 2
            draws = np.zeros((replicates, num, 2))
            observed = np.zeros((num, 2))
            for d, L in POINTS:
                x = arrays(d, L, split)
                base = scores(d, L, split, "expanded", with_ref=False)["wall_multi"]
                scored = [
                    make_candidate(pilot, steps, x, base),
                    0.7 * predict(full, x) + 0.3 * base,
                ]
                if crossfit:
                    scored.extend(
                        [
                            risk(crossfit, x, base),
                            0.7 * np.mean([predict(p, x) for p, st in crossfit], axis=0)
                            + 0.3 * base,
                        ]
                    )
                with np.load(point_dir(d, L) / f"{split}.npz") as raw:
                    y = raw["y"].astype(bool)
                    w = raw["weight"]
                    n = int(raw["shots"])
                policies = [Policy(v) for v in scored]

                def measure(weights):
                    fy = weights * y
                    risks = [p.ranked(weights, fy)[0] for p in policies]
                    prior = fy.sum() / weights.sum()
                    return np.array([[area(r, prior), r[3]] for r in risks]) / len(
                        POINTS
                    )

                observed += measure(w)
                bw = np.empty_like(w)
                strata = [(np.flatnonzero(y), np.flatnonzero(~y), n)]
                for b in range(replicates):
                    resample(strata, rng, bw)
                    draws[b] += measure(bw)
            pairs = [("rank", "ordinary", 0, 1)]
            if crossfit:
                pairs.extend(
                    [("crossfit", "ordinary", 2, 1), ("crossfit", "bag", 2, 3)]
                )
            for name, ref, idx, other in pairs:
                for i, key in enumerate(("nAURC", "LER20")):
                    lo, hi = np.quantile(
                        draws[:, idx, i] - draws[:, other, i], [0.025, 0.975]
                    )
                    out.append(
                        dict(
                            training_fraction=2 * fraction,
                            split=split,
                            method=name,
                            reference=ref,
                            metric=key,
                            difference=observed[idx, i] - observed[other, i],
                            lo95=lo,
                            hi95=hi,
                            replicates=replicates,
                        )
                    )
    REPORT.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT / "paired_differences.csv", out)
    allrows = []
    for fraction in (0.50, 0.25):
        for row in json.loads(
            (DEST / f"scale_{int(1000 * fraction)}_0_result.json").read_text()
        ):
            allrows.append(dict(training_fraction=2 * fraction, **row))
    for row in json.loads((DEST / "crossfit_result.json").read_text()):
        allrows.append(dict(training_fraction=1.0, variant="blend", **row))
    write_csv(REPORT / "point_metrics.csv", allrows)
    models = [WORK / "scale_500_0.cbm", DEST / "reverse_pilot.cbm"]
    for i in range(STAGES):
        models.extend(
            [DEST / f"scale_500_0_rank_{i}.cbm", DEST / f"reverse_rank_{i}.cbm"]
        )
    receipt = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in models}
    (REPORT / "model_hashes.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    verify()
