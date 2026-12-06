"""Metric-weighted LambdaRank continuation using held-out physical training tranches.

Run after sample_scaling.py; only train/augment IDs generate gradients.
"""

import json
import resource
from pathlib import Path

import numpy as np
from scipy.special import expit
from boost import CatBoostClassifier
from catboost import CatBoostRegressor
from data import POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays, metrics, predict
from select_model import scores

DEST = Path("runs/surface-rare-objective")
STAGES = 8
SHRINK = 0.35
COVERAGE = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
TRAPEZOID = np.array([0.1, 0.2, 0.2, 0.2, 0.2, 0.1]) / COVERAGE


def contribution(score, weight):
    """Per-unit failure contribution for exchanging two equal physical masses."""
    sort = np.argsort(score, kind="stable")
    unique, group = np.unique(score[sort], return_inverse=True)
    mass = np.bincount(group, weights=weight[sort]) / weight.sum()
    right = np.cumsum(mass)
    left = right - mass
    inclusion = np.clip((COVERAGE[None, :] - left[:, None]) / mass[:, None], 0, 1)
    return (inclusion @ TRAPEZOID)[np.searchsorted(unique, score)]


def opposite_summary(score, influence, weight):
    # Preserve exact gains for tied and untied operating thresholds. Within
    # each bin the logistic pair gradient uses a weighted representative score.
    keys = np.column_stack([np.rint(score * 12).astype(int), influence])
    _, index = np.unique(keys, axis=0, return_inverse=True)
    mass = np.bincount(index, weights=weight)
    return (
        np.bincount(index, weights=weight * score) / mass,
        np.bincount(index, weights=weight * influence) / mass,
        mass / mass.sum(),
    )


def lambda_terms(z, y, weight):
    gain = contribution(z, weight)
    grad = np.zeros(len(z))
    hess = np.zeros(len(z))
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        other = np.flatnonzero(y != label)
        score, val, mass = opposite_summary(z[other], gain[other], weight[other])
        sign = 2 * label - 1
        denom = weight[rows].sum()
        for start in range(0, len(rows), 512):
            ix = rows[start : start + 512]
            rho = expit(-sign * (z[ix, None] - score))
            # Small global-AUC component retains gradients within flat regions.
            delta = 0.03 + abs(gain[ix, None] - val)
            grad[ix] = sign * (rho * delta @ mass) * weight[ix] / denom
            hess[ix] = ((1 - rho) * rho * delta @ mass) * weight[ix] / denom
    return grad, hess


def cross_entropy_terms(z, y, weight):
    p = expit(z + np.log(100.0))
    tilted = weight * (1 + 99 * y.astype(float)) / weight.sum()
    return (y - p) * tilted, p * (1 - p) * tilted


def load_primary(path):
    m = CatBoostClassifier()
    m.load_model(str(path))
    return m


def assemble(pilot, fraction):
    xs = []
    zs = []
    ys = []
    ws = []
    lengths = []
    for d, L in POINTS:
        xx = []
        yy = []
        ww = []
        for split in ("train", "augment"):
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                n = int(f["shots"])
                ids = f["ids"]
                w = f["weight"]
                y = f["y"]
            take = (ids >= int(fraction * n)) & (ids < int(2 * fraction * n))
            xx.append(arrays(d, L, split)[take])
            yy.append(y[take])
            ww.append(w[take])
        x, y, w = map(np.concatenate, (xx, yy, ww))
        xs.append(x)
        zs.append(predict(pilot, x))
        ys.append(y)
        ws.append(w)
        lengths.append(len(x))
    x, z, y, w = map(np.concatenate, (xs, zs, ys, ws))
    blocks = [
        slice(start, start + n)
        for start, n in zip(np.r_[0, np.cumsum(lengths)[:-1]], lengths)
    ]
    return x, z, y, w, blocks


def raw_score(pilot, stages, features):
    score = predict(pilot, features)
    for stage in stages:
        score += SHRINK * stage.predict(features, thread_count=1)
    return score


def load_continuation(fraction=0.5, objective="rank"):
    name = f"scale_{int(1000 * fraction)}_0"
    pilot = load_primary(WORK / f"{name}.cbm")
    stages = []
    for it in range(STAGES):
        model = CatBoostRegressor()
        model.load_model(str(DEST / f"{name}_{objective}_{it}.cbm"))
        stages.append(model)
    return pilot, stages


def make_candidate(pilot, stages, features, baseline):
    return 0.7 * raw_score(pilot, stages, features) + 0.3 * baseline


def rows_eval(method, pilot, stages):
    rows = []
    for d, L in POINTS:
        for split in ("select", "cal"):
            x = arrays(d, L, split)
            base = scores(d, L, split, "expanded", with_ref=False)["wall_multi"]
            pred = raw_score(pilot, stages, x)
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                w, y = f["weight"], f["y"]
            for variant, s in [("alone", pred), ("blend", 0.7 * pred + 0.3 * base)]:
                rows.append(
                    dict(
                        method=method,
                        variant=variant,
                        d=d,
                        L=L,
                        split=split,
                        **metrics(s, w, y),
                    )
                )
    return rows


def fit_stages(x, z, y, w, blocks, terms, prefix):
    stages = []
    for it in range(STAGES):
        pieces = [terms(z[s], y[s], w[s]) for s in blocks]
        grad, hess = map(np.concatenate, zip(*pieces))
        target = np.clip(grad / hess, -5.0, 5.0)
        # Each stage approximates the diagonal Newton step before damping.
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=35,
            depth=4,
            learning_rate=0.10,
            l2_leaf_reg=10,
            thread_count=1,
            used_ram_limit="590mb",
            random_seed=817363 + it,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, target, sample_weight=hess / hess.mean())
        z += SHRINK * model.predict(x, thread_count=1)
        model.save_model(str(DEST / f"{prefix}_{it}.cbm"))
        stages.append(model)
    return stages


def fit(fraction):
    name = f"scale_{int(1000 * fraction)}_0"
    pilot = load_primary(WORK / f"{name}.cbm")
    end = f"scale_{int(2000 * fraction)}_0"
    full = load_primary(WORK / f"{end}.cbm")
    rows = rows_eval("ordinary", full, [])
    x, initial, y, w, blocks = assemble(pilot, fraction)
    for objective, terms in [
        ("rank", lambda_terms),
        ("cross_entropy", cross_entropy_terms),
    ]:
        z = initial.copy()
        stages = fit_stages(x, z, y, w, blocks, terms, f"{name}_{objective}")
        rows.extend(rows_eval(objective, pilot, stages))
    path = DEST / f"{name}_result.json"
    path.write_text(json.dumps(rows, indent=2))
    for variant in ("alone", "blend"):
        for split in ("select", "cal"):
            for method in ("rank", "cross_entropy", "ordinary"):
                rr = [
                    r
                    for r in rows
                    if (r["variant"], r["split"], r["method"])
                    == (variant, split, method)
                ]
                print(
                    name,
                    variant,
                    split,
                    method,
                    *[
                        np.mean([r[k] for r in rr])
                        for k in ("normalized_area", "ler20")
                    ],
                    flush=True,
                )
    print("maxrss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for fraction in (0.50, 0.25):
        fit(fraction)
