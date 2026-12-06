"""Swap disjoint pilot and rank-update halves and average both directions."""

import gc
import json
import resource
import numpy as np
from boost import CatBoostClassifier
from catboost import CatBoostRegressor
from data import POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays, predict, metrics
from rare_objective import (
    DEST,
    STAGES,
    assemble,
    fit_stages,
    load_continuation,
    lambda_terms,
    load_primary,
    raw_score,
)
from select_model import scores


def first_half():
    xx = []
    yy = []
    ww = []
    blocks = []
    nrows = 0
    for d, L in POINTS:
        first = nrows
        for split in ("train", "augment"):
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                keep = f["ids"] < int(f["shots"]) // 2
                y, w = f["y"][keep], f["weight"][keep]
            xx.append(arrays(d, L, split)[keep])
            yy.append(y)
            ww.append(w)
            nrows += len(y)
        blocks.append(slice(first, nrows))
    return *map(np.concatenate, (xx, yy, ww)), blocks


def fit_reverse():
    init = load_primary(WORK / "scale_500_0.cbm")
    x, _, y, w, blocks = assemble(init, 0.5)
    weights = np.concatenate(
        [w[k] * (1 + 99 * y[k].astype(float)) / w[k].sum() for k in blocks]
    )
    base = CatBoostClassifier(
        loss_function="CrossEntropy",
        iterations=440,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=9.0,
        thread_count=1,
        random_seed=793721,
        used_ram_limit="590mb",
        allow_writing_files=False,
        verbose=False,
    )
    base.fit(x, y.astype(float), sample_weight=weights / weights.mean())
    base.save_model(str(DEST / "reverse_pilot.cbm"))
    del x, y, w, weights
    gc.collect()
    x, y, w, blocks = first_half()
    z = predict(base, x)
    fit_stages(x, z, y, w, blocks, lambda_terms, "reverse_rank")


def load_crossfit():
    rev = load_primary(DEST / "reverse_pilot.cbm")
    models = []
    for it in range(STAGES):
        stage = CatBoostRegressor()
        stage.load_model(str(DEST / f"reverse_rank_{it}.cbm"))
        models.append(stage)
    return (load_continuation(), (rev, models))


def risk(models, x, baseline):
    return (
        0.7 * np.mean([raw_score(p, st, x) for p, st in models], axis=0)
        + 0.3 * baseline
    )


def evaluate():
    models = load_crossfit()
    rows = []
    for d, L in POINTS:
        for split in ("select", "cal"):
            x = arrays(d, L, split)
            base = scores(d, L, split, "expanded", with_ref=False)["wall_multi"]
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                y, w = f["y"], f["weight"]
            for name, z in (
                ("crossfit", risk(models, x, base)),
                (
                    "bag",
                    0.7 * np.mean([predict(p, x) for p, st in models], axis=0)
                    + 0.3 * base,
                ),
            ):
                rows.append(
                    dict(d=d, L=L, method=name, split=split, **metrics(z, w, y))
                )
    (DEST / "crossfit_result.json").write_text(json.dumps(rows, indent=2))
    for name in ("crossfit", "bag"):
        for split in ("select", "cal"):
            group = [r for r in rows if (r["method"], r["split"]) == (name, split)]
            print(
                name,
                split,
                *[np.mean([r[k] for r in group]) for k in ("normalized_area", "ler20")],
            )
    print("maxrss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == "__main__":
    fit_reverse()
    evaluate()
