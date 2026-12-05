import itertools
from pathlib import Path

import numpy as np
import pytest
import stim

from cascade_postselection.catalog_source import IDEAL_Z, SURFACE, load_prepared, prepare
from cascade_postselection.forced_gap import ForcedGap, MechanismModel, Solve, Status, parity
from cascade_postselection.open_window import PairedScoring, run
from cascade_postselection.window_analysis import _evaluate, _freeze, read_run


def exact_factory(checks, priors, *, largest=False):
    choices = np.asarray(list(itertools.product([0, 1], repeat=len(priors))), dtype=np.uint8)
    syndromes = (checks @ choices.T).T & 1
    costs = choices @ (np.log1p(-priors) - np.log(priors))

    def solve(syndrome):
        candidates = np.flatnonzero(np.all(syndromes == syndrome, axis=1))
        if not len(candidates):
            return Solve(None, True)
        index = (np.argmax if largest else np.argmin)(costs[candidates])
        return Solve(choices[candidates[index]], True)

    return solve


def test_virtual_gap_matches_distinct_class_oracle():
    dem = stim.DetectorErrorModel("""
        error(0.2) D0 D1 L0
        error(0.12) D0 L0 L1
        error(0.16) D1 L0
        error(0.07) L1
        detector D75
    """)
    model = MechanismModel.from_dem(dem)
    gap = ForcedGap(model, [0], exact_factory)
    result = gap.virtual([1])
    assert result.status is Status.OK
    assert result.calls == 3
    assert result.hidden.shape == (75,)
    assert result.hidden[0] == 1
    assert model.observables.toarray()[:, -1].tolist() == [0, 1]
    full = parity(model.checks, result.root.correction)
    assert full[0] == 1
    costs = {}
    for choice in itertools.product([0, 1], repeat=len(model.weights)):
        e = np.asarray(choice)
        if np.array_equal(parity(model.checks, e), full):
            key = tuple(parity(model.observables, e))
            costs[key] = min(costs.get(key, np.inf), float(model.weights @ e))
    best, second, *_ = sorted(costs.values())
    assert result.anchored == pytest.approx(second - best)
    assert result.reselecting == pytest.approx(result.anchored)
    assert gap.closed(full).reselecting == pytest.approx(result.anchored)
    with pytest.raises(ValueError, match="1 binary"):
        gap.virtual(full)


def test_anchored_negative_and_invalid_competitor():
    dem = stim.DetectorErrorModel("error(0.1) D0\nerror(0.2) D0 L0")
    model = MechanismModel.from_dem(dem)
    worst = ForcedGap(model, [], lambda checks, priors: exact_factory(checks, priors, largest=True))
    result = worst.closed([1])
    assert result.status is Status.OK
    assert result.anchored < 0
    assert result.reselecting == pytest.approx(-result.anchored)
    assert result.anchor.logical != result.reselected.logical
    model = MechanismModel.from_dem(stim.DetectorErrorModel("error(0.1) D0 L0"))
    gap = ForcedGap(model, [0], exact_factory)
    invalid = gap.virtual([1])
    assert invalid.status is Status.NO_COMPETITOR
    assert np.isnan(invalid.anchored)


def endpoint(tmp_path):
    pytest.importorskip("qec_benchmark_catalog")
    return prepare(tmp_path, SURFACE, {"distance": 3, "rounds": 2, "p": .005}, terminal=IDEAL_Z)


def test_catalog_lock_and_causal_projection(tmp_path):
    point = endpoint(tmp_path)
    assert len(point.visible) == 12
    assert len(point.hidden) == 4
    assert len(point.receipt["observable_order"]) == 1
    assert point.circuit == load_prepared(tmp_path).circuit
    prefix = prepare(tmp_path / "prefix", SURFACE, {"distance": 3, "rounds": 2, "p": .005},
                     terminal=IDEAL_Z, decision_measurements=8)
    assert prefix.circuit == point.circuit
    assert len(prefix.visible) == 4
    assert prefix.receipt["visibility_mode"] == "prefix_visibility"
    path = tmp_path / "raw.dem"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="verification"):
        load_prepared(tmp_path)


def test_shared_labels_resume_and_frozen_evaluation(tmp_path):
    point = endpoint(tmp_path / "point")
    cfg = dict(prepared=str(tmp_path / "point"), decoder="surface_mwpm",
               execution={"seed": 17, "shots": 24, "chunk_size": 13},
               circuit={"recipe": SURFACE, "parameters": {"distance": 3, "rounds": 2, "p": .005},
                        "terminal": IDEAL_Z},
               dataset=str(tmp_path / "shared"), output=str(tmp_path / "validation"),
               scorers=["virtual_gap", "closed_gap"])
    validation = run(cfg)
    _, rows, _ = read_run(validation)
    assert np.all(rows["virtual.calls"] == 3)
    assert np.array_equal(rows["failure"], (rows["prediction"] ^ rows["observable"]).any(axis=1))
    scorer = PairedScoring(cfg, point)
    changed = rows["detector"].copy()
    changed[:, point.hidden] ^= True
    flipped = scorer.open_scores(changed[:, point.visible])
    np.testing.assert_array_equal(rows["score.virtual_gap"], flipped["score.virtual_gap"])
    sample_shard = Path(cfg["dataset"]) / "chunk-00000000.npz.zst"
    before = sample_shard.stat().st_mtime_ns
    alternate = run(dict(cfg, output=str(tmp_path / "alternate"), scorers=["virtual_gap"]))
    _, alternate_rows, _ = read_run(alternate)
    np.testing.assert_array_equal(rows["score.virtual_gap"], alternate_rows["score.virtual_gap"])
    np.testing.assert_array_equal(rows["residual"], alternate_rows["residual"])
    assert sample_shard.stat().st_mtime_ns == before
    assert run(cfg) == validation
    policy = _freeze(validation, tmp_path / "policy.json")
    with pytest.raises(ValueError, match="distinct physical master seed"):
        _evaluate(validation, policy, tmp_path / "bad")
    test = run(dict(cfg, output=str(tmp_path / "test"), dataset=str(tmp_path / "test-data"),
                    execution=dict(cfg["execution"], seed=30)))
    assert _evaluate(test, policy, tmp_path / "analysis").exists()
