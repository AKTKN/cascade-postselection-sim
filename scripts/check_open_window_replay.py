"""Check integrated circuit/model/scorer parity against the verified legacy release."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cascade_postselection.catalog_source import IDEAL_Z, SURFACE, load_prepared, prepare
from cascade_postselection.open_window import CNN
from cascade_postselection.storage import write_json
from cascade_postselection.surface_gap import SurfaceGap, VirtualScores

from openwindow.caliper_large import LargeCaliper
from openwindow.circuits import make_memory
from openwindow.large_evaluation import predict_models, read_phase2
from openwindow.large_train import load_large_model
from openwindow.virtual_prior import VirtualPrior


def verify_release(root):
    manifest = json.loads((root / "provenance/release_manifest.json").read_text())
    for item in manifest["files"]:
        path = root / item["path"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != item["size"] or digest != item["sha256"]:
            raise ValueError(f"archive checksum mismatch: {path}")
    return manifest["source_commit"]


def check(archive, output, count):
    from qec_benchmark_catalog import Catalog

    revision = verify_release(archive)
    details = []
    models = ("d11_tc16", "d11_tc32", "d11_hybrid32", "d11_joint32")
    checkpoints = {name: archive / "results" / name / "model.pt" for name in models}
    original = {name: load_large_model(path)[0] for name, path in checkpoints.items()}
    for d, rounds, p in [(3, i, .005) for i in (1, 2, 3)] + [(3, 1, 0)] + [
            (11, i, .005) for i in (1, 2, 4, 6, 8, 11)]:
        point = prepare(output / "points" / f"d{d}-L{rounds:02}-p{p}", SURFACE,
                        dict(distance=d, rounds=rounds, p=p), terminal=IDEAL_Z)
        old = make_memory(d, rounds, p)
        assert old.circuit == point.circuit, (d, rounds, p)
        assert old.circuit.detector_error_model() == point.raw_dem
        assert tuple(old.visible) == point.visible and tuple(old.hidden) == point.hidden
        base = Catalog.open(offline=True).load_lock(
            output / "points" / f"d{d}-L{rounds:02}-p{p}" / "catalog/lock.json")
        assert base.circuit.num_measurements == point.circuit.num_measurements
        record = dict(distance=d, rounds=rounds, p=p, circuit_sha256=old.digest)
        if d == 11:
            dem = point.circuit.detector_error_model(decompose_errors=True)
            archive_rows = read_phase2(archive / "results" / "d11_casecontrol_test_final" / f"L{rounds:02}", "test")
            cache = archive_rows["raw_scoring"]
            selected = archive_rows["selected"]
            failure = selected["failure"].astype(bool)
            np.testing.assert_allclose(selected["weight"][failure].sum(), archive_rows["metadata"]["physical_failures"])
            rng = np.random.default_rng(73452 + rounds)
            indices = np.sort(np.concatenate([
                rng.choice(group, size=min(len(group), count // 2), replace=False)
                for group in (np.flatnonzero(failure), np.flatnonzero(~failure))
            ]))
            sample = dict(metadata=archive_rows["metadata"], selected={k: a[indices] for k, a in selected.items()},
                          raw_scoring={k: a[indices] for k, a in cache.items()}, scores={})
            bits = np.unpackbits(sample["selected"]["visible_packed"], count=old.nv, axis=1, bitorder="little")
            old_virtual = VirtualPrior(dem, old.hidden).score_visible(bits)
            new_virtual = SurfaceGap(dem, point.visible, point.hidden).virtual(bits)
            np.testing.assert_allclose(new_virtual.gap, old_virtual["virtual_gap"], atol=2e-5, rtol=0)
            np.testing.assert_allclose(new_virtual.root_weight, old_virtual["root_weight"], atol=2e-5, rtol=0)
            powers = 1 << np.arange(old.nh, dtype=np.int64)
            np.testing.assert_array_equal(new_virtual.hidden @ powers, old_virtual["root_hidden"])
            np.testing.assert_array_equal(new_virtual.logical, old_virtual["root_logical"])
            np.testing.assert_allclose(new_virtual.gap, cache["virtual_gap"][indices], atol=2e-5, rtol=0)
            caliper = LargeCaliper(dem, old.hidden, max_online_decodes=30, cache_capacity=0)
            caliper_actual = caliper.score_visible(bits)
            np.testing.assert_allclose(caliper_actual["caliper_q"], cache["caliper_q"][indices], atol=1e-9, rtol=1e-6)
            assert caliper_actual["online_decodes"].max() <= 30 and np.all(new_virtual.calls == 3)
            predict_models(sample, original, len(bits))
            max_delta = {}
            for name, path in checkpoints.items():
                actual = CNN(point, path)(bits, new_virtual)
                expected = sample["scores"][name]
                np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-5, err_msg=f"{name}, L={rounds}")
                max_delta[name] = float(np.max(np.abs(actual - expected)))
            record.update(selected_rows_checked=len(bits), max_cnn_probability_abs_delta=max_delta,
                          max_caliper_calls=int(caliper_actual["online_decodes"].max()),
                          virtual_calls=3, archived_physical_shots=archive_rows["metadata"]["physical_shots"],
                          archived_failures=int(failure.sum()))
        details.append(record)
        print(json.dumps(record), flush=True)
    write_json(output / "archive-integration-check.json", {"source_revision": revision, "checks": details})


def check_all_models(archive, output):
    """Compare each migrated CNN on every retained row against the legacy run."""
    verify_release(archive)
    summary = []
    names = ("d11_tc16", "d11_tc32", "d11_hybrid32", "d11_joint32")
    for split, directory, predictions in (
        ("valid", "d11_casecontrol_valid_m30", "validation"),
        ("test", "d11_casecontrol_test_final", "test"),
    ):
        for rounds in (1, 2, 4, 6, 8, 11):
            key = f"L{rounds:02}"
            point = load_prepared(output / "points" / f"d11-{key}")
            condition = read_phase2(archive / "results" / directory / key, split)
            data, prior = condition["selected"], condition["raw_scoring"]
            fpath = output / "replay" / f"{predictions}_predictions_{key}.npz"
            with np.load(fpath, allow_pickle=False) as values:
                expected = {name: values[name] for name in names}
            models = {name: CNN(point, archive / "results" / name / "model.pt") for name in names}
            n = len(data["failure"])
            delta = dict.fromkeys(names, 0.0)
            for start in range(0, n, 1024):
                batch = slice(start, start + 1024)
                bits = np.unpackbits(data["visible_packed"][batch], axis=1, count=len(point.visible),
                                     bitorder="little")
                root = prior["root_hidden"][batch].astype(np.uint64)
                hidden = ((root[:, None] >> np.arange(len(point.hidden), dtype=np.uint64)) & 1).astype(bool)
                virtual = VirtualScores(prior["virtual_gap"][batch], prior["root_weight"][batch], hidden,
                                        prior["root_logical"][batch], np.full(len(bits), 3))
                for name, model in models.items():
                    predicted = model(bits, virtual)
                    truth = expected[name][batch]
                    np.testing.assert_allclose(predicted, truth, atol=2e-7, rtol=1e-5,
                                               err_msg=f"{name}, {split}, {key}")
                    delta[name] = max(delta[name], float(np.max(np.abs(predicted - truth))))
            record = dict(split=split, rounds=rounds, rows=n, max_probability_abs_delta=delta)
            print(json.dumps(record), flush=True)
            summary.append(record)
    write_json(output / "all-model-probability-parity.json", summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--all-neural", action="store_true")
    args = parser.parse_args()
    if args.rows < 2:
        parser.error("--rows must be at least 2")
    torch.set_num_threads(2)
    if args.all_neural:
        check_all_models(args.archive, args.output)
    else:
        check(args.archive, args.output, args.rows)
