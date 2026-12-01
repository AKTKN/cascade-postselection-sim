from copy import deepcopy
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from cascade_postselection import execution, sampling
from cascade_postselection.analysis import analyze
from cascade_postselection.config import CLOSED, OPEN
from cascade_postselection.storage import read_shard, write_shard
from conftest import ROOT


def _columns(root):
    gathered = {}
    ranges = []
    for path in sorted((root / "shards").glob("*.npz.zst")):
        arrays, meta = read_shard(path)
        ranges.append((meta["first_chunk"], meta["last_chunk"], meta["start"], meta["stop"]))
        for key, value in arrays.items():
            gathered.setdefault(key, []).append(value)
    return {key: np.concatenate(parts) for key, parts in gathered.items()}, ranges


def _equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test_atomic_storage_roundtrip(tmp_path):
    rng = np.random.default_rng(122)
    arrays = dict(
        detectors=rng.integers(0, 2, (19, 13), dtype=bool),
        labels=rng.integers(0, 2, (19, 1), dtype=bool),
        failure=rng.integers(0, 2, 19, dtype=bool),
        logits=np.arange(19, dtype=np.float32)[:, None] / np.float32(7),
        gap=np.float64(1) + np.arange(19) * np.finfo(np.float64).eps,
    )
    path = tmp_path / "packed.npz.zst"
    write_shard(path, arrays, dict(start=103, stop=122, first_chunk=2, last_chunk=4), 15)
    result, metadata = read_shard(path)
    _equal(result, arrays)
    assert all(result[key].dtype == a.dtype for key, a in arrays.items())
    assert metadata["packed"] == dict(detectors=[13], labels=[1], failure=[])
    assert metadata["first_chunk"] == 2


def test_unified_and_standalone_are_aligned_under_worker_counts(make_config, monkeypatch):
    import torch
    import cascade_decoder

    build = cascade_decoder.build_decoder

    def with_nontrivial_logits(*args, **kwargs):
        decoder = build(*args, **kwargs)
        with torch.no_grad():
            decoder.model.mlp2.weight.fill_(0.4)
        return decoder

    monkeypatch.setattr(cascade_decoder, "build_decoder", with_nontrivial_logits)
    opts = {"baselines": ("mwpm_gap", "mwpm")}
    serial = execution.run(make_config("serial", **opts))
    parallel = execution.run(make_config("parallel", workers=3, **opts))
    exported = execution.build(make_config("export"))
    assert (exported / "circuit.stim").is_file()
    assert (exported / "circuit.json").is_file()
    samples = execution.sample(make_config("samples", workers=3, output={"shard_chunks": 3}))
    separate = execution.decode(make_config("decoded", workers=2, **opts), samples)
    expected, ranges = _columns(serial)
    assert np.ptp(expected[f"{OPEN}.logical_logits"]) > 0
    assert not np.array_equal(expected[f"{OPEN}.logical_logits"], expected[f"{CLOSED}.logical_logits"])
    assert ranges == [(0, 1, 0, 10), (2, 3, 10, 20), (4, 4, 20, 23)]
    for other in (parallel, separate):
        actual, found = _columns(other)
        _equal(expected, actual)
        assert ranges == found
    sample_columns, _ = _columns(samples)
    assert set(sample_columns) == {"detectors", "labels"}
    for view in (CLOSED, OPEN):
        failures = expected[f"{view}.logical_predictions"] != sample_columns["labels"]
        np.testing.assert_array_equal(expected[f"{view}.observable_failures"], failures)
        np.testing.assert_array_equal(expected[f"{view}.block_failure"], failures.any(axis=1))
    report = analyze(serial, thresholds=[0.0, 1e4])
    assert report["completed_shots"] == 23
    assert report["raw"][f"{CLOSED}.block_failure"]["errors"] == expected[f"{CLOSED}.block_failure"].sum()
    assert report["curves"][f"{OPEN}.min_abs_logit"]["by_threshold"][1]["shots"] == 0
    assert "closed_only_failure" in report["paired_closed_open"]
    assert (serial / "postselection.png").stat().st_size > 0
    assert (serial / "reliability.png").stat().st_size > 0
    assert json.loads((separate / "run.json").read_text())["timing"]["sampling_seconds"] == 0


def test_reorders_out_of_order_sampling_futures(make_config, monkeypatch):
    calls = []

    class Future:
        def __init__(self, task):
            self.task = task

        def result(self):
            calls.append(self.task.id)
            return sampling._sample_worker(self.task)

    class ReverseReadyExecutor:
        def __init__(self, *, initializer, initargs, **kwargs):
            initializer(*initargs)
            self.finished = []

        def submit(self, function, task):
            self.finished.insert(0, task.id)
            return Future(task)

        def shutdown(self, **kwargs):
            assert self.finished[:2] == [4, 3]

    config = make_config("reordered", workers=2)
    monkeypatch.setattr(sampling, "ProcessPoolExecutor", ReverseReadyExecutor)
    execution.run(config)
    assert calls == [0, 1, 2, 3, 4]


def test_failed_shard_completion_recovers_and_refuses_scientific_changes(make_config, monkeypatch):
    config = make_config("interrupted")
    root = Path(config["output"]["directory"])
    original = execution.write_json

    def fail_state(path, value):
        if path.name == "run.json" and value["completed_shards"] == 1:
            raise OSError("simulated process interruption after shard commit")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(execution, "write_json", fail_state)
        with pytest.raises(OSError, match="interruption"):
            execution.run(config)
    committed = root / "shards" / "00000000.npz.zst"
    assert committed.is_file()
    saved_bytes = committed.read_bytes()
    bad = deepcopy(config)
    bad["observation"]["decision_measurements"] = 8
    with pytest.raises(ValueError, match="scientific configuration"):
        execution.resume(root, bad)
    resumed = deepcopy(config)
    resumed["execution"]["workers"] = 3
    execution.resume(root, resumed)
    assert committed.read_bytes() == saved_bytes
    state = json.loads((root / "run.json").read_text())
    assert state["completed_shots"] == 23
    assert state["recovered_shards_without_writer_timing"] == 1
    expected = execution.run(make_config("control"))
    actual, ranges = _columns(root)
    control, control_ranges = _columns(expected)
    assert ranges == control_ranges
    _equal(actual, control)
    execution.resume(root)
    assert len(list((root / "shards").glob("*.npz.zst"))) == len(ranges)


def test_rejects_changed_checkpoint_on_resume(make_config, tmp_path):
    import torch
    from cascade_decoder import build_decoder, surface_geometry

    path = tmp_path / "model.pt"
    model = build_decoder(dict(H=4, L=1), geometry=surface_geometry(7)).model
    torch.save({"cfg": model.cfg, "ema": model.state_dict()}, path)
    config = make_config("checkpoint", decoder={"checkpoint": str(path)},
                         circuit={"provider": "cascade_surface", "noise": "surface_legacy", "distance": 7, "rounds": 7},
                         execution={"shots": 2, "chunk_size": 2})
    root = execution.run(config)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="scientific configuration or checkpoint changed"):
        execution.resume(root)


def test_raw_retention_defaults_off(make_config):
    out = execution.run(make_config(retain=False))
    arrays, _ = _columns(out)
    assert "detectors" not in arrays
    assert arrays["labels"].shape == (23, 1)
    assert arrays[f"{OPEN}.logical_logits"].dtype == np.float32


def test_external_cli_and_pbs_flow(tmp_path, make_config):
    import os
    from shutil import which

    conda = os.environ.get("CONDA_EXE") or which("conda")
    if not conda:
        pytest.skip("mocked PBS uses an installed Conda")
    env = dict(os.environ, CASCADE_CONDA=conda, PBS_O_WORKDIR=str(ROOT), PBS_NCPUS="4")

    def run(*arguments, **extra):
        return subprocess.run(arguments, cwd=tmp_path, env=dict(env, **extra), text=True,
                              capture_output=True, timeout=75)

    config = make_config("launched", retain=False, execution={"shots": 4, "chunk_size": 4})
    path = tmp_path / "sample config.yaml"
    path.write_text(yaml.safe_dump(config))
    result = run("bash", str(ROOT / "scripts/run_simulation.sh"), str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "launched/run.json").is_file()
    bad = run("bash", str(ROOT / "scripts/run_simulation.sh"), str(tmp_path / "missing.yaml"))
    assert bad.returncode != 0 and "missing.yaml" in bad.stderr
    config["output"]["directory"] = str(tmp_path / "pbs")
    path.write_text(yaml.safe_dump(config))
    dry = run("bash", str(ROOT / "scripts/submit_pbs.sh"), "--dry-run", "--gpu", "--cpus", "4",
              "--walltime", "04:10:00", "--resources", "select=1:ncpus=4:ngpus=1", "--config", str(path))
    assert dry.returncode == 0 and "qsub -q workq" in dry.stdout and "ngpus=1" in dry.stdout
    result = run("bash", str(ROOT / "scripts/pbs_cpu.sh"), CONFIG_FILE=str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "pbs/run.json").is_file()
    result = run("bash", str(ROOT / "scripts/pbs_gpu.sh"), RESUME_RUN=str(tmp_path / "pbs"))
    assert result.returncode == 0, result.stdout + result.stderr
    bad = run("bash", str(ROOT / "scripts/pbs_cpu.sh"), CONFIG_FILE=str(tmp_path / "absent.yaml"))
    assert bad.returncode != 0 and "absent.yaml" in bad.stderr
