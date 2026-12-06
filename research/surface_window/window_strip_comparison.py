"""Paired uncertainty for learning from hard and integrated labels on new physical windows."""

import json
import numpy as np
from boost import CatBoostClassifier
from data import POINTS
from hidden_mixture import WORK
from metrics import Policy, area
from window_strip_estimator import score


def compare(B=1000):
    models = {}
    for key in ("window_failure", "strip_hard", "strip_soft"):
        m = CatBoostClassifier()
        m.load_model(str(WORK / (key + ".cbm")))
        models[key] = m
    pairs = (("strip_soft", "strip_hard"), ("strip_soft", "window_failure"))
    results = np.zeros((len(pairs), B, 2))
    points = np.zeros((len(pairs), 2))
    for d, length in POINTS:
        with np.load(WORK / f"d{d}_L{length}_window_strip.npz") as f:
            x, y = f["native_x"][8192:], f["native_y"][8192:].astype(float)
        ranks = {k: Policy(score(m, x)) for k, m in models.items()}
        rng = np.random.default_rng([892881, d, length])
        for b in range(-1, B):
            w = np.ones(len(y)) if b < 0 else rng.poisson(1, len(y))
            fy = w * y
            values = {}
            for k, rank in ranks.items():
                r, _, _, _ = rank.ranked(w, fy)
                values[k] = np.array([r[3], area(r, fy.sum() / w.sum())])
            for j, (lhs, rhs) in enumerate(pairs):
                dest = points[j] if b < 0 else results[j, b]
                dest += (values[lhs] - values[rhs]) / len(POINTS)
    out = []
    for j, (lhs, rhs) in enumerate(pairs):
        lo, hi = np.quantile(results[j], [0.025, 0.975], axis=0)
        out.append(
            dict(
                candidate=lhs,
                comparison=rhs,
                replicates=B,
                metrics=["LER80", "nAURC"],
                difference=points[j].tolist(),
                low95=lo.tolist(),
                high95=hi.tolist(),
            )
        )
    (WORK / "window_strip_paired.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    compare()
