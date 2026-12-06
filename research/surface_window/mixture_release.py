"""Verify the deployed estimator and collect inference weights without per-shot training data."""

import argparse
import json
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from data import POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays
from mixture_inference import VisibleEstimator
from mixture_selection import dependencies, digest, frozen_rule
from select_model import scores, write_csv


def verify():
    rule = frozen_rule()
    rows = []
    for d, length in POINTS:
        start = time.monotonic()
        estimator = VisibleEstimator(d, length)
        with np.load(point_dir(d, length) / "select.npz") as f:
            physical = f["packed"][:19]
        vis = np.unpackbits(physical, axis=1, bitorder="little")[
            :, estimator.features.point.visible
        ]
        packed = np.packbits(vis, axis=1, bitorder="little")
        expected = rule(
            scores(d, length, "select", "expanded", with_ref=False)["wall_multi"][
                : len(vis)
            ],
            arrays(d, length, "select", True)[: len(vis)],
        )
        actual = estimator(packed)
        reversed_ = estimator(packed[::-1])
        chunked = np.r_[estimator(packed[:7]), estimator(packed[7:])]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=3e-5)
        np.testing.assert_allclose(actual, chunked, rtol=1e-6, atol=3e-6)
        np.testing.assert_allclose(actual, reversed_[::-1], rtol=1e-6, atol=3e-6)
        rows.append(
            dict(
                d=d,
                L=length,
                rows=len(vis),
                max_abs_diff=float(max(abs(actual - expected))),
                elapsed_seconds=time.monotonic() - start,
            )
        )
        print(rows[-1], flush=True)
    write_csv(WORK / "inference_check.csv", rows)


def bundle():
    root = Path.cwd().resolve()
    record = json.loads((WORK / "mixture_freeze.json").read_text())
    name = WORK / "surface_window_estimators.zip"
    files = set(dependencies(record["method"])) | {
        WORK / "mixture_freeze.json",
        WORK / "window_failure.cbm",
        WORK / "window_failure.json",
    }
    strip_record = json.loads((WORK / "window_strip_freeze.json").read_text())
    files.add(WORK / "window_strip_freeze.json")
    if strip_record["selected"] != "previous_window_model":
        files.add(WORK / (strip_record["selected"] + ".cbm"))
    for d, length in POINTS:
        files.update(
            p for p in (point_dir(d, length) / "point").rglob("*") if p.is_file()
        )
    with ZipFile(name, "w", ZIP_DEFLATED, compresslevel=6) as out:
        for path in sorted(files):
            out.write(path, path.resolve().relative_to(root))
    with ZipFile(name) as check:
        assert check.testzip() is None
    # The supplied historical CNN is a separate input to the checkout.
    # Publish generated weights and geometry, keeping that supplied weight local.
    published = Path("docs/research/rare_learning/inference_assets.zip")
    with ZipFile(published, "w", ZIP_DEFLATED, compresslevel=6) as out:
        for path in sorted(files):
            if path.name != "model.pt":
                out.write(path, path.resolve().relative_to(root))
    with ZipFile(published) as check:
        assert check.testzip() is None
    (WORK / "bundle.json").write_text(
        json.dumps(
            dict(
                file=str(name),
                sha256=digest(name),
                members=len(files),
                bytes=name.stat().st_size,
                published_sha256=digest(published),
                includes="original estimator, corrected window model and nine prepared points",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("verify", "bundle", "predict", "predict-window"))
    ap.add_argument("--d", type=int)
    ap.add_argument("--L", type=int)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.action == "verify":
        verify()
    elif a.action == "bundle":
        bundle()
    else:
        if (a.d, a.L) not in POINTS or a.input is None or a.output is None:
            ap.error("provide a supported point, visible input .npy and output .npy")
        bits = np.load(a.input, mmap_mode="r", allow_pickle=False)
        if a.action == "predict":
            result = VisibleEstimator(a.d, a.L)(bits)
        else:
            from window_risk_learning import FreeClassRisk
            from boost import CatBoostClassifier
            from cascade_postselection.window_endpoint import zero_buffer
            from data import load_prepared

            point = zero_buffer(load_prepared(point_dir(a.d, a.L) / "point"))
            n = len(point.visible)
            if (
                bits.dtype != np.uint8
                or bits.ndim != 2
                or bits.shape[1] != (n + 7) // 8
                or (n % 8 and np.any(bits[:, -1] >> (n % 8)))
            ):
                raise ValueError("invalid packed visible syndromes")
            selection = json.loads((WORK / "window_strip_freeze.json").read_text())[
                "selected"
            ]
            if selection == "previous_window_model":
                feature = FreeClassRisk(point, a.d, a.L).batch
                checkpoint = "window_failure"
            else:
                from window_ambiguity_learning import StripModel

                feature = StripModel(a.d, a.L).features
                checkpoint = selection
            model = CatBoostClassifier()
            weights = WORK / (checkpoint + ".cbm")
            expected = json.loads((WORK / "window_strip_freeze.json").read_text())[
                "checkpoints"
            ][checkpoint]
            if digest(weights) != expected:
                raise ValueError(f"checkpoint hash mismatch for {weights}")
            model.load_model(str(weights))
            result = np.empty(len(bits))
            for j in range(0, len(bits), 64):
                v = np.unpackbits(bits[j : j + 64], axis=1, count=n, bitorder="little")
                x = feature(v)[0]
                result[j : j + len(x)] = model.predict(
                    x, prediction_type="RawFormulaVal", thread_count=1
                )
        np.save(a.output, result)
