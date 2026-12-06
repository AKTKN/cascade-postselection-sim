"""Fit the prespecified four-member negative-subsampling ensemble across nine points."""

import hashlib
import json
import resource
import time

import numpy as np
from learn_mixture import arrays, metrics
from boost import CatBoostClassifier
from catboost import sum_models
from data import POINTS, point_dir, save
from rare_controls import DOC, RUN, SEEDS, TILT, fit, load_geometry
from select_model import scores, write_csv

MEMBERS = ("uniform_offset", "adaptive_offset", "uniform_offset", "adaptive_offset")
FRACTION = 0.20


def candidates():
    models = []
    receipts = []
    for seed, method in zip(SEEDS, MEMBERS):
        start = time.monotonic()
        train = (load_geometry(d, L, ("train", "augment")) for d, L in POINTS)
        model, counts = fit(train, method, FRACTION, seed, 440)
        models.append(model)
        receipts.append(
            dict(
                seed=seed,
                method=method,
                fraction=FRACTION,
                seconds=time.monotonic() - start,
                **counts,
            )
        )
        print(receipts[-1], flush=True)
    artifact = RUN / "all_controls_ensemble.cbm"
    merged = sum_models(models, weights=[1 / len(models)] * len(models))
    merged.save_model(str(artifact))
    reloaded = CatBoostClassifier()
    reloaded.load_model(str(artifact))
    rows = []
    for d, L in POINTS:
        collected = []
        for split in ("select", "cal"):
            x = arrays(d, L, split)
            baseline = scores(d, L, split, "expanded", with_ref=False)["wall_multi"]
            component = reloaded.predict(
                x, prediction_type="RawFormulaVal", thread_count=1
            ) - np.log(TILT)
            if split == "select":
                separate = np.mean(
                    [
                        m.predict(x, prediction_type="RawFormulaVal", thread_count=1)
                        for m in models
                    ],
                    axis=0,
                ) - np.log(TILT)
                np.testing.assert_allclose(component, separate, rtol=1e-8, atol=1e-9)
            z = 0.70 * component + 0.30 * baseline
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                w, y = f["weight"], f["y"]
            for name, values in (
                ("member_mean", component),
                ("ensemble", z),
                ("baseline", baseline),
            ):
                rows.append(
                    dict(d=d, L=L, split=split, method=name, **metrics(values, w, y))
                )
            collected.append((component, z, baseline, w, y))
            save(RUN / f"d{d}_L{L}_{split}_ensemble.npz", component=component, z=z)
        c, z, b, w, y = map(np.concatenate, zip(*collected))
        for name, values in (("member_mean", c), ("ensemble", z), ("baseline", b)):
            rows.append(
                dict(d=d, L=L, split="select+cal", method=name, **metrics(values, w, y))
            )
    write_csv(DOC / "all_ensemble_validation.csv", rows)
    report = dict(
        model=artifact.name,
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        points=POINTS,
        fraction=FRACTION,
        iterations=440,
        blend=[0.7, 0.3],
        tilt=TILT,
        members=receipts,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (DOC / "all_ensemble.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "select",
        {
            k: float(
                np.mean(
                    [
                        r["normalized_area"]
                        for r in rows
                        if r["split"] == "select" and r["method"] == k
                    ]
                )
            )
            for k in ("member_mean", "ensemble", "baseline")
        },
        flush=True,
    )
    print("model", report["sha256"], "maxRSS_KiB", report["max_rss_kib"], flush=True)


def predict_ensemble(model, wall_and_mixture, wall_multi):
    """Return risk ranking from geometry-tagged wall+24 mixture features and the prior estimator."""
    component = model.predict(
        wall_and_mixture, prediction_type="RawFormulaVal", thread_count=1
    ) - np.log(TILT)
    return 0.70 * component + 0.30 * wall_multi


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    candidates()
