"""Normalize a small YAML schema into an explicit run configuration."""

from copy import deepcopy
from math import isfinite
from pathlib import Path

import yaml

CLOSED = "closed_reproduction"
OPEN = "open_visible_transfer"
VIEWS = (CLOSED, OPEN)

DEFAULTS = {
    "circuit": dict(provider="stim_rotated", code="surface", basis="X", distance=3, rounds=3,
                    noise="stim_uniform", p=0.006, resource=None, visible_rounds=None, observables=None),
    "observation": dict(views=list(VIEWS), policy="absent", decision_measurements=None, visible_detectors=None),
    "decoder": dict(checkpoint=None, H=8, L=1, seed=7, device="cpu", backend="torch", precision="auto",
                    weights="ema", baselines=[], soft_outputs=["abs_logit", "min_abs_logit", "bit_error_probability"]),
    "execution": dict(shots=128, seed=931, chunk_size=32, workers=1, batch_size=16, max_inflight=4,
                      threads=1, max_buffer_mib=512),
    "output": dict(directory=None, retain_samples=False, compression=15, shard_chunks=8),
    "analysis": dict(acceptance=[1.0, 0.9, 0.75, 0.5, 0.25, 0.1], thresholds=[], confidence=0.95),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _choices(values, choices):
    return isinstance(values, list) and all(isinstance(v, str) and v in choices for v in values) and len(
        set(values)) == len(values)


def load_config(path):
    path = Path(path).resolve()
    with path.open() as stream:
        return resolve_config(yaml.safe_load(stream), path.parent)


def resolve_config(source, relative_to):
    require(isinstance(source, dict), "configuration must be a YAML mapping")
    require(not source.keys() - (DEFAULTS.keys() | {"name", "profile"}), "unknown top-level configuration key")
    config = deepcopy(DEFAULTS)
    for key in ("name", "profile"):
        val = source.get(key)
        require(isinstance(val, str) and val.strip(), f"{key} must be a nonempty string")
        config[key] = val
    for section in DEFAULTS:
        values = source.get(section, {})
        require(isinstance(values, dict), f"{section} must be a mapping")
        unknown = values.keys() - DEFAULTS[section].keys()
        require(not unknown, f"unknown {section} keys: {sorted(map(str, unknown))}")
        config[section].update(values)
    c, o, d, e, f, a = (config[key] for key in DEFAULTS)
    providers = {
        "stim_rotated": ("surface", {"stim_uniform"}),
        "cascade_surface": ("surface", {"surface_legacy"}),
        "cascade_bb72": ("bb72", {"uniform", "depspam_fm"}),
        "stim_file": (c["code"], {"external"}),
    }
    require(c["code"] in ("surface", "bb72") and c["provider"] in providers, "unknown code or circuit provider")
    code, noise = providers[c["provider"]]
    require(c["code"] == code and c["noise"] in noise, "code/noise must match the circuit provider")
    require(c["basis"] in ("X", "Z"), "basis must be X or Z")
    native_observables = list(range(1 if c["code"] == "surface" else 12))
    if c["observables"] is not None:
        require(isinstance(c["observables"], list) and all(_integer(i) for i in c["observables"]) and
                c["observables"] == native_observables, "observables must use the native circuit order")
    c["observables"] = native_observables
    if c["provider"] in ("cascade_surface", "cascade_bb72") or c["code"] == "bb72":
        require(c["basis"] == "X", "the released Cascade layout uses X memory")
    require(_integer(c["distance"], 2) and _integer(c["rounds"], 1), "invalid distance or syndrome rounds")
    if c["provider"] == "cascade_surface":
        require(c["rounds"] == c["distance"], "the legacy surface profile uses rounds=distance")
    if c["code"] == "bb72":
        require(c["rounds"] == c["distance"] == 6, "BB72 has distance and rounds equal to 6")
    require(_number(c["p"]) and 0 <= c["p"] < 0.5, "p must be in [0, 0.5)")
    explicit = c["visible_rounds"]
    require(explicit is None or (_integer(explicit) and explicit <= c["rounds"]), "invalid visible_rounds")
    require(c["provider"] != "stim_file" or explicit is not None, "stim_file requires an explicit visible_rounds")
    require(_choices(o["views"], VIEWS) and o["views"], "observation.views must contain named closed/open views")
    require(o["policy"] == "absent", "open_visible_transfer supports the absent token policy")
    require(o["decision_measurements"] is None or _integer(o["decision_measurements"]), "invalid measurement cutoff")
    ids = o["visible_detectors"]
    require(ids is None or (isinstance(ids, list) and all(_integer(i) for i in ids) and ids == sorted(set(ids))),
            "visible_detectors must be ascending unique nonnegative detector IDs")
    require(_integer(d["H"], 4) and d["H"] % 4 == 0 and _integer(d["L"], 1), "H must be divisible by four and L positive")
    require(_integer(d["seed"]) and d["seed"] < 2**64, "invalid model seed")
    require(isinstance(d["device"], str) and (d["device"] in ("cpu", "cuda") or
            (d["device"].startswith("cuda:") and d["device"][5:].isdigit())), "select cpu, cuda, or cuda:N")
    require(d["backend"] in ("torch", "triton") and d["precision"] in ("auto", "fp32", "bf16"), "invalid backend or precision")
    require(d["backend"] != "triton" or (c["code"] == "bb72" and d["device"].startswith("cuda")),
            "Triton requires CUDA and BB72")
    require(d["weights"] in ("ema", "model"), "weights must be ema or model")
    require(_choices(d["baselines"], ("mwpm", "mwpm_gap")), "supported baselines are mwpm and mwpm_gap")
    require(_choices(d["soft_outputs"], ("abs_logit", "min_abs_logit", "bit_error_probability")), "unknown neural soft output")
    for key, value in e.items():
        require(_integer(value, 0 if key == "seed" else 1), f"execution.{key} must be an integer")
    require(e["seed"] < 2**64, "master seed must fit in an unsigned 64-bit integer")
    require(type(f["retain_samples"]) is bool, "retain_samples must be a boolean")
    require(_integer(f["compression"], 1) and f["compression"] <= 22, "compression must be between 1 and 22")
    require(_integer(f["shard_chunks"], 1), "shard_chunks must be positive")
    for key, lo, hi in (("acceptance", 0, 1), ("thresholds", -float("inf"), float("inf"))):
        vals = a[key]
        require(isinstance(vals, list) and all(_number(v) and lo < v <= hi for v in vals), f"invalid analysis.{key}")
    require(_number(a["confidence"]) and 0 < a["confidence"] < 1, "confidence must be strictly between zero and one")
    require(f["directory"] is not None, "output.directory is required")
    require((c["provider"] in ("stim_file", "cascade_bb72")) == (c["resource"] is not None),
            "circuit.resource is required for stim_file and cascade_bb72 only")
    for section, key in ((c, "resource"), (d, "checkpoint"), (f, "directory")):
        if section[key] is not None:
            require(isinstance(section[key], str) and section[key], f"{key} must be a path")
            section[key] = str((Path(relative_to) / Path(section[key]).expanduser()).resolve())
    return config
