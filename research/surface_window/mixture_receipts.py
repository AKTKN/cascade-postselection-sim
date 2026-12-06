"""Collect experiment identities and the simultaneous readout-assisted comparison."""

import importlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import beta

from boost import CatBoostClassifier
from data import POINTS, point_dir
from hidden_mixture import WORK
from mixture_report import DOC
from select_model import write_csv


def revision(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def receipts():
    points = []
    for idx, (d, length) in enumerate(POINTS):
        root = point_dir(d, length)
        point = json.loads((root / "point/point.json").read_text())
        training = []
        for s in ("train", "augment", "select", "cal"):
            with np.load(root / f"{s}.npz") as f:
                training.append(
                    dict(
                        tranche=s,
                        shots=int(f["shots"]),
                        failures=int(f["y"].sum()),
                        controls=int((f["y"] == 0).sum()),
                        seed=int(f["seed"]),
                    )
                )
        with np.load(WORK / f"d{d}_L{length}_fresh.npz") as f:
            fresh = dict(
                shots=int(f["shots"]),
                seed=int(f["seed"]),
                failures=int(f["y"].sum()),
                retained_controls=int((f["y"] == 0).sum()),
            )
        points.append(
            dict(
                d=d,
                L=length,
                visible=len(point["visible_detectors"]),
                hidden=len(point["hidden_detectors"]),
                circuit_sha256=point["circuit_sha256"],
                raw_dem_sha256=point["raw_dem_sha256"],
                terminal_protocol=point["terminal_protocol"],
                original_shots=training,
                fresh=fresh,
            )
        )
    modules = {}
    for name in (
        "stim",
        "pymatching",
        CatBoostClassifier.__module__.split(".")[0],
        "torch",
        "numpy",
        "scipy",
        "numba",
        "rsmf",
    ):
        m = importlib.import_module(name)
        modules[name] = dict(
            version=getattr(m, "__version__", "unversioned"), origin=m.__file__
        )
    run = dict(
        p=0.005,
        memory_basis="Z",
        buffer_rounds=0,
        platform=platform.platform(),
        python=platform.python_version(),
        source_base="0741d3a",
        points=points,
        packages=modules,
        related_sources={
            repo: revision(Path("..") / repo)
            for repo in ("cascade-decoder", "qec-benchmark-catalog")
        },
        original_acceptance_grid=[0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        bootstrap=2000,
    )
    (DOC / "experiment.json").write_text(json.dumps(run, indent=2) + "\n")
    for name in (
        "mixture_freeze.json",
        "inference_check.csv",
        "bundle.json",
        "information_bound.json",
        "targeted_bound.json",
        "bound_checks.json",
        "isolated_replay.json",
    ):
        shutil.copyfile(WORK / name, DOC / name)
    shutil.copyfile(
        WORK / "window_strip_paired.json",
        DOC / "corrected" / "window_strip_paired.json",
    )
    from targeted_bound import OUTER_SEEDS, OUTER, INNER, REPEATS

    outer_rows = []
    for seed in OUTER_SEEDS:
        with np.load(WORK / f"mixbound_n{OUTER}_k{INNER}_s{seed}.npz") as values:
            draws = values["draws"]
            if draws.shape != (REPEATS, OUTER):
                raise ValueError("incomplete outer trajectories")
            outer_rows.extend(
                dict(seed=seed, index=i, mean_weighted_failure=r)
                for i, r in enumerate(draws.mean(0))
            )
    write_csv(DOC / "targeted_outer.csv", outer_rows)
    corrected = []
    for d, length in POINTS:
        name = (
            "window_oracle_check.json"
            if (d, length) == (11, 4)
            else f"window_oracle_d{d}_L{length}.json"
        )
        result = json.loads((WORK / name).read_text())
        shutil.copyfile(WORK / name, DOC / "corrected" / name)
        file = "strip.json" if (d, length) == (11, 4) else f"d{d}_L{length}.json"
        strip = json.loads((DOC / "window_bound" / file).read_text())
        row = result["rows"][0]
        delta = 0.01 / (2 * len(POINTS))
        n = result["shots"]
        a = row["accepted"]
        k = row["accepted_failures"]
        lo = beta.ppf(delta, a, n - a + 1)
        hi = beta.ppf(1 - delta, k + 1, n - k) / 0.8
        lower = next(
            r["certified_LER_lower"] for r in strip["curves"] if r["coverage"] == 0.8
        )
        corrected.append(
            dict(
                d=d,
                L=length,
                shots=n,
                seed=result["seed"],
                threshold=row["threshold"],
                accepted=a,
                accepted_failures=k,
                lower_coverage=lo,
                visible_lower80=lower,
                signed_oracle_upper80=hi if lo >= 0.8 else "",
                min_ratio=lower / hi if lo >= 0.8 else "",
                separates_by_10pct=bool(lo >= 0.8 and lower > 1.1 * hi),
            )
        )
    write_csv(DOC / "corrected" / "simultaneous_limits.csv", corrected)


if __name__ == "__main__":
    receipts()
