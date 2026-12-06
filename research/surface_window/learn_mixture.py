"""Train candidates on original training tranches, choose on selection, freeze before fresh labels."""

import argparse
import json
import numpy as np
from scipy.special import expit
from boost import read, teacher, CatBoostClassifier
from data import POINTS, point_dir
from hidden_mixture import WORK
from metrics import Policy, area
from select_model import scores


def arrays(d, L, split, coupled=False):
    x = read(d, L, split, "wall", False)
    with np.load(WORK / f"d{d}_L{L}_{split}_K3.npz") as f:
        parts = [x, f["features"]]
    if coupled:
        with np.load(WORK / f"d{d}_L{L}_{split}_coupled.npz") as f:
            parts.append(f["features"])
    return np.column_stack(parts).astype(np.float32)


def train(name, points, coupled=False):
    xs = []
    ws = []
    ts = []
    for d, L in points:
        ds = point_dir(d, L)
        x = np.concatenate([arrays(d, L, s, coupled) for s in ("train", "augment")])
        fields = []
        for s in ("train", "augment"):
            with np.load(ds / f"{s}.npz") as f, np.load(ds / f"{s}_features.npz") as g:
                fields.append((f["y"], f["weight"], g["closed"]))
        y, w, c = map(np.concatenate, zip(*fields))
        q, _ = teacher(c, y, w)
        if name == "hard":
            target = y
        elif name == "soft":
            target = 0.1 * y + 0.9 * q
        elif name == "tail":
            # Smooth closed risk over a wider range of margins to learn from near misses.
            target = 0.2 * y + 0.8 * expit(-0.35 * c)
        else:
            raise ValueError(name)
        tilt = 100.0
        norm = 1 + (tilt - 1) * target
        xs.append(x)
        ts.append(tilt * target / norm)
        ws.append((w / w.sum()) * norm)
    x, t, w = map(np.concatenate, (xs, ts, ws))
    model = CatBoostClassifier(
        loss_function="CrossEntropy",
        iterations=440,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=9,
        thread_count=2,
        random_seed=793721,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, t, sample_weight=w / w.mean())
    return model


def predict(model, x):
    return model.predict(x, prediction_type="RawFormulaVal", thread_count=1) - np.log(
        100.0
    )


def compare(d, L, s, models, coupled=False):
    x = arrays(d, L, s, coupled)
    prior = scores(d, L, s, "expanded")
    base = prior["wall_multi"]
    out = {
        "baseline": base,
        "posterior_average": x[:, -30 if coupled else -7],
        "virtual": prior["virtual"],
        "closed": prior["closed_abs"],
    }
    for name, m in models.items():
        z = predict(m, x)
        out[name] = z
        out[name + "_blend"] = 0.7 * z + 0.3 * base
    if coupled:
        out["joint_cost"] = -x[:, -3]
    return out


def metrics(s, w, y):
    r, n, *_ = Policy(s).ranked(w, w * y)
    return dict(
        ler20=float(r[3]),
        errors20=float(n[3]),
        normalized_area=float(area(r, (w @ y) / w.sum())),
    )


def fit(points, tag, coupled=False):
    models = {}
    for name in ("hard", "soft", "tail"):
        m = train(name, points, coupled)
        m.save_model(str(WORK / f"{tag}_{name}.cbm"))
        models[name] = m
    board = []
    rows = []
    for d, L in points:
        with np.load(point_dir(d, L) / "select.npz") as f:
            w, y = f["weight"], f["y"]
        for k, z in compare(d, L, "select", models, coupled).items():
            rows.append(dict(d=d, L=L, method=k, **metrics(z, w, y)))
    for k in sorted({r["method"] for r in rows}):
        a = [r for r in rows if r["method"] == k]
        board.append(
            dict(method=k, avg_area=float(np.mean([r["normalized_area"] for r in a])))
        )
    board.sort(key=lambda r: r["avg_area"])
    out = dict(points=points, rows=rows, leaderboard=board)
    (WORK / f"{tag}_training.json").write_text(json.dumps(out, indent=2))
    print(tag, board, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--coupled", action="store_true")
    a = ap.parse_args()
    fit(
        POINTS[:3] if a.pilot else POINTS,
        ("pilot" if a.pilot else "all") + ("_joint" if a.coupled else ""),
        a.coupled,
    )
