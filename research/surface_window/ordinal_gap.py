"""Estimate the conditional distribution of the oracle margin using only visible features."""

import json
import numpy as np
from scipy.special import softmax
from data import POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays, metrics
from boost import CatBoostClassifier
from select_model import scores

CUTS = np.array([1.2, 3, 6, 10, 16])


def fit(points, tag):
    xs = []
    ys = []
    ws = []
    cal = {}
    for d, L in points:
        x = []
        b = []
        ww = []
        events = []
        for s in ("train", "augment"):
            x.append(arrays(d, L, s, True))
            with np.load(point_dir(d, L) / f"{s}_features.npz") as f:
                b.append(np.searchsorted(CUTS, f["closed"]))
            with np.load(point_dir(d, L) / f"{s}.npz") as f:
                ww.append(f["weight"])
                events.append(f["y"])
        w = np.concatenate(ww)
        bins = np.concatenate(b)
        event = np.concatenate(events)
        nk = np.bincount(bins, weights=w, minlength=len(CUTS) + 1)
        fk = np.bincount(bins, weights=w * event, minlength=len(CUTS) + 1)
        cal[f"{d}_{L}"] = ((fk + 0.5) / (nk + 1)).tolist()
        xs += x
        ys.append(bins)
        ws.append(w / w.sum())
    x, y, w = map(np.concatenate, (xs, ys, ws))
    tilt = np.array([25, 17, 9, 4, 2, 1.0])
    w *= tilt[y]
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=350,
        depth=5,
        learning_rate=0.075,
        l2_leaf_reg=9,
        thread_count=2,
        random_seed=867712,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y, sample_weight=w / w.mean())
    model.save_model(str(WORK / f"{tag}_ordinal.cbm"))
    (WORK / f"{tag}_ordinal.json").write_text(
        json.dumps(dict(tilt=tilt.tolist(), rates=cal), indent=2)
    )
    board = []
    for d, L in points:
        prob = softmax(
            model.predict(
                arrays(d, L, "select", True),
                prediction_type="RawFormulaVal",
                thread_count=1,
            )
            - np.log(tilt),
            axis=1,
        )
        pred = np.log(prob @ cal[f"{d}_{L}"])
        base = scores(d, L, "select", "expanded")["wall_multi"]
        with np.load(point_dir(d, L) / "select.npz") as f:
            w, y = f["weight"], f["y"]
        board.append(
            [
                metrics(pred, w, y)["normalized_area"],
                metrics(0.5 * base + 0.5 * pred, w, y)["normalized_area"],
            ]
        )
    print("direct/ensemble", np.mean(board, axis=0), flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    fit(POINTS[:3] if a.pilot else POINTS, "pilot" if a.pilot else "all")
