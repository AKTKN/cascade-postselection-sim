"""Independent finite-sample upper bounds on the corrected window's readout-assisted risks."""

import argparse
import json
import numpy as np
import pymatching
from scipy.stats import beta
from buffer0_data import DEST
from cascade_postselection.window_endpoint import zero_buffer
from data import point_dir, load_prepared
from features import Margins
from hidden_mixture import WORK
from window_risk_learning import FreeClassRisk


def main(d, length, shots):
    p = zero_buffer(load_prepared(point_dir(d, length) / "point"))
    root = FreeClassRisk(p, d, length).root
    full = Margins(p, d, length)
    native = pymatching.Matching.from_detector_error_model(p.matching_dem)
    with (
        np.load(DEST / f"d{d}_L{length}" / "scores.npz") as z,
        np.load(DEST / f"d{d}_L{length}" / "shots.npz") as archive,
    ):
        thresholds = []
        for key in ("closed_for_open", "closed_abs", "closed_abs"):
            gap = -z[key]
            order = np.argsort(gap)
            mass = np.cumsum(archive["weight"][order])
            thresholds.append(gap[order][np.searchsorted(mass, 0.19 * mass[-1])])
    seed = 86978003 + 1000 * (d - 11) + (length - 4)
    sampler = p.circuit.compile_detector_sampler(seed=seed)
    yes = np.zeros(3, np.int64)
    wrong = np.zeros(3, np.int64)
    total = np.zeros(3, np.int64)
    for off in range(0, shots, 512):
        det, o = sampler.sample(min(512, shots - off), separate_observables=True)
        b = np.zeros((len(det), p.circuit.num_detectors + 1), np.uint8)
        b[:, p.visible] = det[:, p.visible]
        a = root.decode_batch(b)[:, 0]
        closed = native.decode_batch(det)[:, 0]
        c, signed = full.offline(det, a)
        absolute = abs(c[:, 0] - c[:, 1])
        keep = np.column_stack([signed, absolute, absolute]) >= thresholds
        failure = np.column_stack([a ^ o[:, 0], closed ^ o[:, 0], a ^ o[:, 0]]).astype(
            bool
        )
        yes += keep.sum(0)
        wrong += (keep & failure).sum(0)
        total += failure.sum(0)
    rows = []
    delta = 0.01 / 6
    for j, (name, which) in enumerate(
        (("signed", "open"), ("absolute", "closed"), ("absolute", "open"))
    ):
        lo = beta.ppf(delta, yes[j], shots - yes[j] + 1)
        hi = beta.ppf(1 - delta, wrong[j] + 1, shots - wrong[j]) / 0.8
        rows.append(
            dict(
                score=name,
                failure_of=which,
                threshold=thresholds[j],
                shots=shots,
                all_failures=int(total[j]),
                accepted=int(yes[j]),
                accepted_failures=int(wrong[j]),
                fixed_rule_ler=wrong[j] / yes[j],
                coverage_lower=lo,
                top80_ler_upper=hi if lo >= 0.8 else None,
            )
        )
    result = dict(
        d=d, L=length, seed=seed, shots=shots, simultaneous_confidence=0.99, rows=rows
    )
    (
        WORK
        / (
            "window_oracle_check.json"
            if (d, length) == (11, 4)
            else f"window_oracle_d{d}_L{length}.json"
        )
    ).write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=11)
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--shots", type=int, default=600000)
    a = parser.parse_args()
    main(a.d, a.L, a.shots)
