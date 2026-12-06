"""Train with the conditional probability of window failure after integrating a terminal strip."""

import argparse
import json
import hashlib

import numpy as np

from boost import CatBoostClassifier
from buffer0_data import DEST
from data import POINTS, save
from hidden_mixture import WORK
from metrics import Policy, area
from select_model import write_csv
from window_ambiguity_learning import StripModel


def collect(idx):
    d, length = POINTS[idx]
    path = WORK / f"d{d}_L{length}_window_strip.npz"
    if path.exists():
        return
    features = StripModel(d, length)
    training_seed = 8730000 + idx * 1000
    test_seed = training_seed + 300
    train = features.training(training_seed)
    simulator = features.point.circuit.compile_detector_sampler(seed=test_seed)
    rows = []
    for _ in range(128):
        det, obs = simulator.sample(256, separate_observables=True)
        x, width, prediction = features.features(det[:, features.point.visible])
        rows.append((x, prediction ^ obs[:, 0]))
    native_x, native_y = map(np.concatenate, zip(*rows))
    extras = []
    with np.load(DEST / f"d{d}_L{length}" / "shots.npz") as f:
        packed = f["packed"]
    for start in range(0, len(packed), 128):
        vis = np.unpackbits(packed[start : start + 128], axis=1, bitorder="little")[
            :, features.point.visible
        ]
        extras.append(features.strip_features(vis))
    save(
        path,
        **train,
        native_x=native_x,
        native_y=native_y,
        archive_extra=np.concatenate(extras),
        training_seed=training_seed,
        test_seed=test_seed,
    )
    print(d, length, len(train["y"]), train["y"].mean(), train["q"].mean(), flush=True)


def metrics(score, y):
    w = np.ones(len(y))
    risk, count, *_ = Policy(score).ranked(w, y.astype(float))
    return dict(ler80=risk[3], errors80=count[3], nAURC=area(risk, y.mean()))


def score(model, x):
    return model.predict(
        x[:, : len(model.feature_names_)],
        prediction_type="RawFormulaVal",
        thread_count=1,
    )


def fit():
    train = []
    valid = []
    for d, length in POINTS:
        with np.load(WORK / f"d{d}_L{length}_window_strip.npz") as f:
            train.append((f["x"], f["y"], f["q"]))
            valid.append((f["native_x"][:8192], f["native_y"][:8192]))
    x, y, q = map(np.concatenate, zip(*train))
    base = CatBoostClassifier()
    base.load_model(str(WORK / "window_failure.cbm"))
    models = {"previous_window_model": base}
    for name, target in (("strip_hard", y), ("strip_soft", q)):
        model = CatBoostClassifier(
            loss_function="CrossEntropy",
            iterations=440,
            depth=6,
            l2_leaf_reg=10,
            learning_rate=0.07,
            thread_count=2,
            random_seed=8739551,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, target.astype(float))
        model.save_model(str(WORK / (name + ".cbm")))
        models[name] = model
    board = {
        name: float(
            np.mean([metrics(score(model, xx), yy)["nAURC"] for xx, yy in valid])
        )
        for name, model in models.items()
    }
    choice = min(board, key=board.get)
    record = dict(
        selected=choice,
        selection_nAURC=board,
        new_training_shots=len(y),
        per_point_validation=8192,
        per_point_independent_test=24576,
        checkpoints={
            name: hashlib.sha256((WORK / (name + ".cbm")).read_bytes()).hexdigest()
            for name in ("strip_hard", "strip_soft", "window_failure")
        },
    )
    freeze = WORK / "window_strip_freeze.json"
    if freeze.exists() and json.loads(freeze.read_text()) != record:
        raise ValueError("existing window freeze differs")
    freeze.write_text(json.dumps(record, indent=2) + "\n")
    rows = []
    for d, length in POINTS:
        with np.load(WORK / f"d{d}_L{length}_window_strip.npz") as f:
            test, truth = f["native_x"][8192:], f["native_y"][8192:]
            with np.load(WORK / f"d{d}_L{length}_projected_window.npz") as g:
                archive = np.column_stack([g["archived"], f["archive_extra"]]).astype(
                    np.float32
                )
        for key, model in models.items():
            rows.append(
                dict(
                    d=d,
                    L=length,
                    method=key,
                    shots=len(truth),
                    **metrics(score(model, test), truth),
                )
            )
        save(
            WORK / f"d{d}_L{length}_window_strip_predictions.npz",
            archive=score(models[choice], archive),
        )
    write_csv(WORK / "window_strip_test.csv", rows)
    print(record, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("points", nargs="*", type=int)
    a = ap.parse_args()
    if not a.points:
        fit()
    for i in a.points:
        collect(i)
