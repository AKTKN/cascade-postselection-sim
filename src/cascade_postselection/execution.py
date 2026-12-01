"""Public Python stages for exported circuits, samples, predictions, and resume."""

from contextlib import closing, contextmanager
from copy import deepcopy
import fcntl
from importlib.metadata import version
import json
import logging
import os
from math import ceil
from pathlib import Path
from platform import python_version
import subprocess
from time import perf_counter

import numpy as np
import stim
import yaml

from .circuits import build_circuit, decoder_geometry
from .config import load_config, require
from .sampling import chunk_plan, sample_chunks
from .storage import read_shard, write_json, write_shard, write_text

FORMAT = 1
LOG = logging.getLogger(__name__)


@contextmanager
def _exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"a writer is active in {root}") from error
        yield


def validate(config):
    """Validate the physical observation contract and static decoder geometry."""
    profile = build_circuit(config)
    geometry = decoder_geometry(config, profile)
    require(len(geometry.t) == profile.circuit.num_detectors, "geometry does not match detector count")
    if config["decoder"]["checkpoint"]:
        require(config["circuit"]["provider"] in ("cascade_surface", "cascade_bb72"),
                "released checkpoints require the native Cascade circuit layout")
        require(Path(config["decoder"]["checkpoint"]).is_file(), "checkpoint is unavailable")
    return profile


def _export(config, profile, root):
    circuit_path = root / "circuit.stim"
    text = str(profile.circuit)
    if circuit_path.exists():
        require(circuit_path.read_text() == text, "physical circuit differs from the exported circuit")
    else:
        write_text(circuit_path, text)
    path = root / "config.yaml"
    if not path.exists():
        write_text(path, yaml.safe_dump(config, sort_keys=False))
    else:
        require(load_config(path) == config, "output directory already has a different resolved configuration")
    write_json(root / "circuit.json", profile.metadata())


def build(config):
    """Export the physical circuit and static measurement visibility."""
    profile = build_circuit(config)
    root = Path(config["output"]["directory"])
    with _exclusive(root):
        require(not (root / "run.json").exists(), "output directory already contains a run")
        _export(config, profile, root)
    return root


def _physical_signature(config):
    e = config["execution"]
    return {key: e[key] for key in ("shots", "seed", "chunk_size")}


def _signature(config, stage):
    signature = deepcopy(config)
    for key in ("workers", "max_inflight", "max_buffer_mib"):
        signature["execution"].pop(key)
    signature.pop("analysis")
    signature["output"].pop("compression")
    if stage != "sample":
        path = signature["decoder"]["checkpoint"]
        if path:
            stat = Path(path).stat()
            signature["checkpoint_file"] = {"size": stat.st_size, "modified_ns": stat.st_mtime_ns}
    return signature


def _revision(package_file):
    for root in Path(package_file).resolve().parents:
        if (root / ".git").exists():
            result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=False,
                                    capture_output=True, text=True)
            return result.stdout.strip() or None
    return None


def _versions(stage):
    out = {"python": python_version(), "stim": stim.__version__, "numpy": np.__version__,
           "simulator": version("cascade-postselection-sim"), "simulator_revision": _revision(__file__)}
    if stage != "sample":
        import cascade_decoder
        import torch
        out.update(torch=torch.__version__, decoder=version("cascade-decoder"),
                   decoder_revision=_revision(cascade_decoder.__file__),
                   scipy=version("scipy"), pymatching=version("pymatching"))
    return out


def _read_state(root):
    state = json.loads((root / "run.json").read_text())
    require(state["format"] == FORMAT, "unsupported run format")
    return state


def _paths(root):
    return sorted((root / "shards").glob("*.npz.zst"))


def _shard_name(number):
    return f"{number:08d}.npz.zst"


def _add_completion(state, metadata, writing_seconds):
    require(metadata["first_chunk"] == state["completed_chunks"] and metadata["start"] == state["completed_shots"],
            "noncontiguous committed chunk range")
    state["completed_shards"] += 1
    state["completed_chunks"] = metadata["last_chunk"] + 1
    state["completed_shots"] = metadata["stop"]
    for key, seconds in metadata["timing"].items():
        state["timing"][key] += seconds
    state["timing"]["writing_seconds"] += writing_seconds
    for key, value in metadata["failures"].items():
        old = state["failures"].get(key, np.zeros_like(value))
        state["failures"][key] = (np.asarray(old) + value).tolist()


def _recover(root, state, execution, shard_chunks):
    paths = _paths(root)
    require(len(paths) >= state["completed_shards"], "a committed shard is missing")
    for number, path in enumerate(paths):
        require(path.name == _shard_name(number), "shard sequence is not contiguous")
        if number >= state["completed_shards"]:
            _, metadata = read_shard(path, select=())
            first = number * shard_chunks
            last = min(ceil(execution["shots"] / execution["chunk_size"]), first + shard_chunks) - 1
            require(metadata["first_chunk"] == first and metadata["last_chunk"] == last and
                    metadata["start"] == first * execution["chunk_size"] and
                    metadata["stop"] == min(execution["shots"], (last + 1) * execution["chunk_size"]),
                    "orphan shard does not match the configured chunk partition")
            _add_completion(state, metadata, 0.0)
            state["recovered_shards_without_writer_timing"] += 1
            write_json(root / "run.json", state)


def _source_batches(source, tasks, profile, config):
    saved = load_config(source / "config.yaml")
    state = _read_state(source)
    e = config["execution"]
    require(state["stage"] == "sample" or saved["output"]["retain_samples"], "source run has no saved detectors")
    require(state["completed_shots"] == e["shots"], "source run is incomplete")
    require(_physical_signature(config) == _physical_signature(saved), "sampling partition or seed differs from source")
    require((source / "circuit.stim").read_text() == str(profile.circuit), "physical circuit differs from source")
    saved_paths = _paths(source)
    loaded_shard = None
    for task in tasks:
        shard = task.id // saved["output"]["shard_chunks"]
        if shard != loaded_shard:
            arrays, meta = read_shard(saved_paths[shard], select=("detectors", "labels"))
            loaded_shard = shard
        offset = task.start - meta["start"]
        require(offset >= 0 and task.start + task.count <= meta["stop"] and
                meta["first_chunk"] <= task.id <= meta["last_chunk"], "source shard does not cover the requested chunk")
        sl = slice(offset, offset + task.count)
        yield task, arrays["detectors"][sl], arrays["labels"][sl], 0.0


def _store_group(root, state, output, group):
    start = perf_counter()
    first, last = group[0][0], group[-1][0]
    columns = {key: np.concatenate([batch[1][key] for batch in group]) for key in group[0][1]}
    keys = ("sampling_seconds", "inference_seconds", "baseline_seconds")
    timing = dict(zip(keys, map(sum, zip(*(batch[2] for batch in group)))))
    failures = {key: values.sum(axis=0).tolist() for key, values in columns.items() if
                key.endswith((".block_failure", ".observable_failures"))}
    metadata = dict(first_chunk=first.id, last_chunk=last.id, start=first.start, stop=last.start + last.count,
                    timing=timing, failures=failures)
    path = root / "shards" / _shard_name(state["completed_shards"])
    write_shard(path, columns, metadata, output["compression"])
    _add_completion(state, metadata, perf_counter() - start)
    write_json(root / "run.json", state)


def _check_buffer(config, profile, source):
    e, out = config["execution"], config["output"]
    d, k = profile.circuit.num_detectors, profile.circuit.num_observables
    rows = min(e["shots"], e["chunk_size"])
    outstanding = min(e["max_inflight"] if e["workers"] > 1 else 1, ceil(e["shots"] / rows))
    shard_rows = min(e["shots"], out["shard_chunks"] * rows)
    src_rows = 0
    if source:
        saved = load_config(source / "config.yaml")
        src_rows = min(e["shots"], saved["output"]["shard_chunks"] * saved["execution"]["chunk_size"])
    estimated = (2 * outstanding * rows + 4 * shard_rows + 3 * src_rows) * (d + k * 32 + 96)
    require(estimated <= e["max_buffer_mib"] * 2**20,
            "estimated data buffers exceed max_buffer_mib; reduce chunk_size, max_inflight, or shard_chunks")


def _execute(config, stage, *, source=None, restarting=False):
    root = Path(config["output"]["directory"])
    source = Path(source).resolve() if source else None
    require(stage != "decode" or source is not None, "decode requires a source sample directory")
    require(source != root, "decode output must differ from the sample directory")
    with _exclusive(root):
        allocation = os.environ.get("CASCADE_ALLOCATED_CPUS")
        if allocation:
            e = config["execution"]
            sampler_cpus = min(e["workers"], e["max_inflight"]) if e["workers"] > 1 and stage != "decode" else 0
            owner_cpus = e["threads"] if stage != "sample" else 1
            require(sampler_cpus + owner_cpus <= int(allocation), "sampling workers and inference threads exceed PBS CPUs")
        profile = build_circuit(config)
        _check_buffer(config, profile, source)
        text = str(profile.circuit)
        e, o = config["execution"], config["output"]
        signature, versions = _signature(config, stage), _versions(stage)
        if restarting:
            state = _read_state(root)
            require(state["signature"] == signature, "saved scientific configuration or checkpoint changed")
            require(state["versions"] == versions, "software versions or source revisions differ from the interrupted run")
            require((root / "circuit.stim").read_text() == text and
                    json.loads((root / "circuit.json").read_text()) == profile.metadata(),
                    "physical circuit or observation mapping changed")
            _recover(root, state, e, o["shard_chunks"])
        else:
            require(not (root / "run.json").exists(), "output already contains a run; use resume or a new directory")
            _export(config, profile, root)
            (root / "shards").mkdir(exist_ok=True)
            require(not _paths(root), "output contains unclaimed shards")
            state = dict(format=FORMAT, stage=stage, signature=signature, versions=versions,
                         profile=config["profile"], circuit=profile.metadata(),
                         checkpoint=Path(config["decoder"]["checkpoint"]).name if config["decoder"]["checkpoint"] else None,
                         views=config["observation"]["views"], input_policy=config["observation"]["policy"],
                         sample_source=str(source) if source else None, completed_shards=0, completed_chunks=0,
                         completed_shots=0, recovered_shards_without_writer_timing=0, failures={},
                         timing={key: 0.0 for key in ("sampling_seconds", "inference_seconds",
                                                    "baseline_seconds", "writing_seconds")},
                         seed_rule="SeedSequence([master_seed, BLAKE2b-64 of Stim circuit text, chunk_id]) -> uint64",
                         unsupported_scores=None if stage != "sample" else [])
            write_json(root / "run.json", state)
        if state["completed_shots"] == e["shots"]:
            return root
        infer = None
        if stage != "sample":
            from .decoders import PairedInference
            infer = PairedInference(config, profile)
            if state["unsupported_scores"] is None:
                state["unsupported_scores"] = infer.unavailable
                for reason in infer.unavailable:
                    LOG.warning("%s", reason)
                write_json(root / "run.json", state)
        tasks = (t for t in chunk_plan(text, e) if t.id >= state["completed_chunks"])
        batches = (_source_batches(source, tasks, profile, config) if stage == "decode" else
                   sample_chunks(profile.circuit, tasks, workers=e["workers"], max_inflight=e["max_inflight"]))
        group = []
        with closing(batches):
            for task, detectors, labels, sampling_seconds in batches:
                require(detectors.dtype == labels.dtype == bool and
                        detectors.shape == (task.count, profile.circuit.num_detectors) and
                        labels.shape == (task.count, profile.circuit.num_observables), "invalid sampled batch shape")
                columns, inference_seconds, baseline_seconds = (
                    infer(detectors, labels) if infer is not None else ({"labels": labels}, 0.0, 0.0))
                if stage == "sample" or o["retain_samples"]:
                    columns["detectors"] = detectors
                group.append((task, columns, (sampling_seconds, inference_seconds, baseline_seconds)))
                if len(group) == o["shard_chunks"] or task.start + task.count == e["shots"]:
                    _store_group(root, state, o, group)
                    group.clear()
        require(state["completed_shots"] == e["shots"], "execution did not complete the requested shots")
    return root


def sample(config):
    """Sample and retain bit-packed native detections and labels."""
    return _execute(config, "sample")


def decode(config, samples):
    """Decode saved aligned samples without drawing any new shots."""
    return _execute(config, "decode", source=samples)


def run(config):
    """Generate, sample, and decode a physical memory experiment."""
    return _execute(config, "run")


def resume(directory, config=None):
    """Resume the stored stage using its saved configuration or a compatible override."""
    root = Path(directory).resolve()
    state = _read_state(root)
    config = load_config(root / "config.yaml") if config is None else config
    require(Path(config["output"]["directory"]).resolve() == root, "resume output directory changed")
    return _execute(config, state["stage"], source=state["sample_source"], restarting=True)
