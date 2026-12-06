"""Fit visible-window error risk on the physical endpoint with silent last-round noise removed."""

import argparse
import json
import numpy as np
from boost import CatBoostClassifier
from buffer0_data import DEST
from cascade_postselection.window_endpoint import zero_buffer
from data import POINTS, load_prepared, point_dir, save
from features import Margins, weights
from hidden_mixture import WORK
from metrics import summaries
from select_model import write_csv
import pymatching


class FreeClassRisk:
    def __init__(self, point, d, length):
        self.point = point
        match = Margins(point, d, length)
        self.logical = point.circuit.num_detectors
        hidden = set(point.hidden)
        self.root = pymatching.Matching()
        for a, b, info in match.root.edges():
            kw = dict(
                weight=info["weight"],
                fault_ids={0} if 0 in info["fault_ids"] else set(),
            )
            if b is None:
                self.root.add_boundary_edge(a, **kw)
            else:
                self.root.add_edge(a, b, **kw)
        self.root.set_boundary_nodes(hidden | {self.logical})
        self.graphs = []
        rng = np.random.default_rng(850123 + 31 * d + length)
        for terminal_scale, noise in (
            (1, 0),
            (0.55, 0),
            (1.65, 0),
            (1, 0.23),
            (1, 0.40),
        ):
            graph = pymatching.Matching()
            for a, b, info in match.original.edges():
                w = info["weight"] * (
                    terminal_scale if a in hidden or b in hidden else 1.0
                )
                if noise:
                    w *= np.exp(noise * rng.normal() - 0.5 * noise**2)
                if b is None:
                    graph.add_boundary_edge(a, weight=w)
                else:
                    graph.add_edge(a, b, weight=w)
            graph.set_boundary_nodes(hidden)
            self.graphs.append(graph)
        self.d, self.length = d, length

    def batch(self, vis):
        b = np.zeros((len(vis), self.logical + 1), np.uint8)
        b[:, self.point.visible] = vis
        pred, root_cost = self.root.decode_batch(b, return_weights=True)
        sign = 1.0 - 2.0 * pred[:, 0]
        parts = [
            np.full(len(b), self.d),
            np.full(len(b), self.length),
            vis.sum(1),
            root_cost,
        ]
        for graph in self.graphs:
            c = weights(graph, b[:, :-1])
            parts.extend([(c[:, 1] - c[:, 0]) * sign, c.min(1) - root_cost])
        return np.column_stack(parts).astype(np.float32), pred[:, 0]


def cache(i):
    d, length = POINTS[i]
    out = WORK / f"d{d}_L{length}_projected_window.npz"
    if out.exists():
        return
    p = zero_buffer(load_prepared(point_dir(d, length) / "point"))
    model = FreeClassRisk(p, d, length)
    seed = 8551720 + i
    sampler = p.circuit.compile_detector_sampler(seed=seed)
    chunks = []
    for off in range(0, 32768, 256):
        full, obs = sampler.sample(256, separate_observables=True)
        x, pred = model.batch(full[:, p.visible])
        chunks.append((x, pred ^ obs[:, 0]))
    x, y = map(np.concatenate, zip(*chunks))
    with np.load(DEST / f"d{d}_L{length}" / "shots.npz") as f:
        packed, pred = f["packed"], f["visible_prediction"]
    archived = []
    for j in range(0, len(packed), 64):
        v = np.unpackbits(packed[j : j + 64], axis=1, bitorder="little")[:, p.visible]
        ax, ap = model.batch(v)
        np.testing.assert_array_equal(ap, pred[j : j + 64])
        archived.append(ax)
    save(out, x=x, y=y, archived=np.concatenate(archived), seed=seed)
    print(d, length, len(y), int(y.sum()), flush=True)


def fit():
    training, selection, evaluation = [], [], []
    for d, length in POINTS:
        with np.load(WORK / f"d{d}_L{length}_projected_window.npz") as f:
            x, y = f["x"], f["y"]
            training.append((x[:24576], y[:24576]))
            selection.append((x[24576:], y[24576:]))
            evaluation.append(f["archived"])
    x, y = map(np.concatenate, zip(*training))
    model = CatBoostClassifier(
        iterations=300,
        depth=5,
        l2_leaf_reg=10,
        learning_rate=0.08,
        thread_count=2,
        random_seed=854291,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y)
    model.save_model(str(WORK / "window_failure.cbm"))
    board = {"class_gap": [], "boosted_gap": []}
    for x, y in selection:
        v = {
            "class_gap": -x[:, 4],
            "boosted_gap": model.predict(x, prediction_type="RawFormulaVal"),
        }
        for k, st in summaries(v, np.ones(len(y)), y.astype(float)).items():
            board[k].append(st["nAURC"])
    best = min(board, key=lambda k: np.mean(board[k]))
    rows = []
    for (d, length), x in zip(POINTS, evaluation):
        dest = DEST / f"d{d}_L{length}"
        with np.load(dest / "shots.npz") as data, np.load(dest / "scores.npz") as old:
            y = data["obs"] ^ data["visible_prediction"]
            w = data["weight"]
            z = {
                k: old[k]
                for k in (
                    "wall_multi",
                    "virtual",
                    "closed_abs",
                    "closed_for_open",
                    "open_class_gap",
                )
            }
            np.testing.assert_allclose(
                z["open_class_gap"], -x[:, 4], atol=6e-5, rtol=2e-6
            )
            z["selected"] = (
                model.predict(x, prediction_type="RawFormulaVal")
                if best == "boosted_gap"
                else -x[:, 4]
            )
            for k, metrics in summaries(z, w, y).items():
                rows.append(dict(d=d, L=length, method=k, **metrics))
    record = dict(
        selected=best,
        validation={k: float(np.mean(a)) for k, a in board.items()},
        training_shots=9 * 24576,
        selection_shots=9 * 8192,
        assessment="previously reported independent circuit shots, 200000 per geometry",
    )
    (WORK / "window_failure.json").write_text(json.dumps(record, indent=2) + "\n")
    write_csv(WORK / "window_failure.csv", rows)
    print(record, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("points", nargs="*", type=int)
    a = ap.parse_args()
    if not a.points:
        fit()
    for i in a.points:
        cache(i)
