"""Local catalog-backed paired scoring for the fixed closed-decoder target."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Protocol
import fcntl
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from .catalog_source import IDEAL_Z, PhysicalPoint, digest, load_prepared, prepare
from .config import require
from .forced_gap import (
    BPLSD_OPTIONS, BPOSD_OPTIONS, RELAY_OPTIONS, ForcedGap, MechanismModel, Status,
    bplsd_factory, bposd_factory, relay_factory,
)
from .sampling import chunk_plan
from .storage import read_shard, write_json, write_shard
from .surface_gap import SurfaceGap, VirtualScores


MATRIX_DECODERS = {
    "bplsd": (bplsd_factory, "ldpc", BPLSD_OPTIONS),
    "bposd": (bposd_factory, "ldpc", BPOSD_OPTIONS),
    "relay": (relay_factory, "relay-bp", RELAY_OPTIONS),
}


SCORES = {"virtual_gap", "closed_gap", "virtual_reselecting", "closed_reselecting",
          "cnn", "caliper_b18_b6_m30"}


class OnlineScorer(Protocol):
    def __call__(self, visible: np.ndarray, virtual: VirtualScores | None) -> np.ndarray: ...


@dataclass(frozen=True)
class ScorerSpec:
    direction: str
    implementation: str
    factory: Callable[[PhysicalPoint], OnlineScorer]
    surface_virtual: bool = False


_online_scorers: dict[str, ScorerSpec] = {}


def register_open_scorer(name: str, spec: ScorerSpec):
    """Register a local scorer before loading config. No shot truth enters its API."""
    require(bool(name) and all(c.isalnum() or c == "_" for c in name) and name not in SCORES
            and name not in _online_scorers, "scorer name is invalid or already registered")
    require(spec.direction in ("larger", "smaller") and bool(spec.implementation),
            "scorer requires direction and an implementation identity")
    _online_scorers[name] = spec


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    require(isinstance(cfg, dict), "window configuration must be a mapping")
    allowed = {"circuit", "prepared", "output", "execution", "decoder", "scorers", "checkpoint", "dataset"}
    require(set(cfg) <= allowed and allowed - {"checkpoint", "dataset"} <= set(cfg), "invalid window configuration keys")
    c = cfg["circuit"]
    require(isinstance(c, dict) and {"recipe", "parameters", "terminal"} <= set(c)
            and set(c) <= {"recipe", "parameters", "terminal", "expected_terminal_qubits",
                           "terminal_trailing_measurements", "decision_measurements", "offline"},
            "invalid catalog circuit configuration")
    require(isinstance(c["parameters"], dict), "circuit.parameters must be a mapping")
    require(type(c.get("offline", True)) is bool, "circuit.offline must be a boolean")
    for key in ("prepared", "output", "checkpoint", "dataset"):
        if key in cfg:
            require(isinstance(cfg[key], str) and cfg[key], f"{key} must be a path")
            cfg[key] = str((path.parent / Path(cfg[key]).expanduser()).resolve())
    cfg.setdefault("dataset", str(Path(cfg["output"]) / "dataset"))
    require(cfg["dataset"] != cfg["output"], "dataset and scoring output must use different directories")
    e = cfg["execution"]
    require(isinstance(e, dict) and set(e) == {"shots", "chunk_size", "seed"}
            and all(type(e[k]) is int and e[k] > 0 for k in ("shots", "chunk_size"))
            and type(e["seed"]) is int and 0 <= e["seed"] < 2**64,
            "execution requires positive shots and chunk_size, and a uint64 seed")
    require(cfg["decoder"] in {"surface_mwpm", *MATRIX_DECODERS}, "select surface_mwpm, bplsd, bposd or relay")
    scores = cfg["scorers"]
    require(isinstance(scores, list) and scores and all(isinstance(s, str) and s in SCORES | _online_scorers.keys() for s in scores)
            and len(set(scores)) == len(scores), "select unique supported scorer names")
    require(("cnn" in scores) == ("checkpoint" in cfg), "cnn scorer requires a checkpoint")
    if cfg["decoder"] == "surface_mwpm":
        require(not set(scores).intersection({"virtual_reselecting", "closed_reselecting"}),
                "surface_mwpm exposes its exact absolute gap")
    else:
        require(not any(_online_scorers[name].surface_virtual for name in set(scores) & _online_scorers.keys()),
                "registered scorer requires surface virtual features")
        require(not set(scores).intersection({"cnn", "caliper_b18_b6_m30"}),
                "archived Caliper and CNN require the historical surface matching model")
    return cfg


class CNN:
    def __init__(self, point, path):
        from cascade_decoder.open_window import load_checkpoint
        from cascade_decoder.open_window.inputs import SurfaceWindow

        require(point.receipt["terminal_protocol"] == IDEAL_Z
                and point.receipt["visibility_mode"] == "endpoint_sweep",
                "archived CNN requires the ideal surface Z endpoint with its full visible history")
        params = point.receipt["catalog"]["parameters"]
        self.inputs = SurfaceWindow(point.circuit.get_detector_coordinates(), point.visible, point.hidden,
                                    distance=params["distance"], rounds=params["rounds"], p=params["p"])
        self.model, checkpoint = load_checkpoint(path)
        model_cfg = self.model.config
        require(model_cfg.distance == params["distance"] and params["rounds"] <= model_cfg.max_rounds
                and model_cfg.hidden_bits == len(point.hidden), "CNN checkpoint geometry does not match")
        self.architecture = checkpoint["architecture"]
        coords = checkpoint.get("hidden_coords")
        if coords is not None and len(coords):
            require(np.array_equal(coords, self.inputs.hidden_coords), "CNN hidden order does not match")

    def __call__(self, visible, virtual):
        import torch

        kwargs = {}
        if self.architecture != "temporal_channels":
            kwargs = {"virtual_gap": virtual.gap, "root_weight": virtual.root_weight,
                      "virtual_hidden": virtual.hidden}
        with torch.inference_mode():
            output = self.model(torch.from_numpy(self.inputs.tokens(visible)),
                                torch.from_numpy(self.inputs.context(len(visible), **kwargs)))
            return output["risk_logit"].sigmoid().numpy()


class PairedScoring:
    def __init__(self, config, point):
        self.point = point
        self.requested = set(config["scorers"])
        self.surface = config["decoder"] == "surface_mwpm"
        self.cnn = self.caliper = None
        self.custom = {name: _online_scorers[name].factory(point)
                       for name in sorted(self.requested & _online_scorers.keys())}
        self.custom_virtual = any(_online_scorers[name].surface_virtual for name in self.custom)
        require(self.surface or not self.custom_virtual, "registered scorer requires surface virtual features")
        if self.surface:
            require(point.receipt["catalog"]["identity"]["family"] == "surface",
                    "surface_mwpm requires a surface catalog circuit")
            from pymatching import Matching

            dem = point.circuit.detector_error_model(decompose_errors=True)
            self.model_sha = digest(dem)
            self.label_decoder = Matching.from_detector_error_model(dem)
            self.gap = SurfaceGap(dem, point.visible, point.hidden)
            if "caliper_b18_b6_m30" in self.requested:
                # Use the byte-verified reference implementation for this profile.
                from openwindow.caliper_large import LargeCaliper

                self.caliper = LargeCaliper(dem, point.hidden, B=18, b=6, max_online_decodes=30,
                                            cache_capacity=0)
            if "cnn" in self.requested:
                self.cnn = CNN(point, config["checkpoint"])
        else:
            self.model_sha = point.receipt["raw_dem_sha256"]
            self.gap = ForcedGap(MechanismModel.from_dem(point.raw_dem), point.visible,
                                 MATRIX_DECODERS[config["decoder"]][0])

    def _generic_columns(self, bits, *, closed):
        prefix = "closed" if closed else "virtual"
        requested = self.requested.intersection({f"{prefix}_gap", f"{prefix}_reselecting"})
        if not requested:
            return {}
        scorer = self.gap.closed if closed else self.gap.virtual
        values = [scorer(row) for row in bits]
        k = self.point.circuit.num_observables
        cols = {
            f"{prefix}.status": np.array([score.status for score in values], dtype=np.uint8),
            f"{prefix}.calls": np.array([score.calls for score in values], dtype=np.uint16),
            f"{prefix}.converged": np.array([sum(score.converged) for score in values], dtype=np.uint16),
            f"{prefix}.iterations": np.array([sum(n or 0 for n in score.iterations) for score in values],
                                             dtype=np.uint32),
            f"{prefix}.anchor_cost": np.array([score.anchor.cost if score.anchor else np.nan for score in values]),
            f"{prefix}.reselected_cost": np.array([score.reselected.cost if score.reselected else np.nan
                                                   for score in values]),
            f"{prefix}.forced_valid": np.array([score.forced_valid or (False,) * k for score in values], dtype=bool),
            f"{prefix}.reselected": np.array([score.reselected.logical if score.reselected else (0,) * k
                                               for score in values], dtype=bool),
        }
        if f"{prefix}_gap" in requested:
            cols[f"score.{prefix}_gap"] = np.array([score.anchored for score in values])
        if f"{prefix}_reselecting" in requested:
            cols[f"score.{prefix}_reselecting"] = np.array([score.reselecting for score in values])
        if not closed:
            cols["virtual.hidden"] = np.array([score.hidden if score.hidden is not None else
                                              np.zeros(len(self.point.hidden), dtype=bool)
                                              for score in values], dtype=bool)
        return cols

    def open_scores(self, visible):
        if not self.surface:
            cols = self._generic_columns(visible, closed=False)
        else:
            cols = {}
        root = None
        if self.surface and (self.requested.intersection({"virtual_gap", "cnn"}) or self.custom_virtual):
            root = self.gap.virtual(visible)
            cols.update({"virtual.hidden": root.hidden, "virtual.anchor_cost": root.root_weight,
                         "virtual.calls": root.calls, "virtual.logical": root.logical,
                         "virtual.gap": root.gap})
            if "virtual_gap" in self.requested:
                cols["score.virtual_gap"] = root.gap
            if self.cnn:
                cols["score.cnn"] = self.cnn(visible, root)
        if self.caliper:
            values = self.caliper.score_visible(visible)
            cols["score.caliper_b18_b6_m30"] = values["caliper_score"]
            cols["caliper.calls"] = values["online_decodes"]
        for name, scorer in self.custom.items():
            values = np.asarray(scorer(visible.copy(), root if _online_scorers[name].surface_virtual else None),
                                dtype=np.float64)
            require(values.shape == (len(visible),), f"scorer {name} returned the wrong score shape")
            cols[f"score.{name}"] = values
        return cols

    def closed_scores(self, detectors):
        if not self.surface:
            return self._generic_columns(detectors, closed=True)
        if "closed_gap" in self.requested:
            return {"score.closed_gap": self.gap.closed(detectors),
                    "closed.calls": np.full(len(detectors), 2, dtype=np.uint16)}
        return {}

    def labels(self, detectors, observables):
        if self.surface:
            predictions = self.label_decoder.decode_batch(detectors).astype(bool)
        else:
            candidates = [self.gap.label_prediction(row) for row in detectors]
            require(all(c is not None for c in candidates), "fixed closed decoder returned an invalid candidate")
            predictions = np.array([candidate.logical for candidate in candidates], dtype=bool)
        require(predictions.shape == observables.shape, "fixed decoder must preserve native observable order")
        residual = observables ^ predictions
        return dict(residual=residual, failure=residual.any(axis=1), prediction=predictions,
                    **{"label.calls": np.ones(len(detectors), dtype=np.uint8)})


@contextmanager
def _run_lock(directory):
    with (directory / ".coordinator.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another coordinator owns this output directory") from error
        yield


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _manifest(cfg, point, scorer):
    dependencies = {"stim": version("stim"), "numpy": version("numpy"), "scipy": version("scipy")}
    if scorer.surface:
        dependencies["pymatching"] = version("pymatching")
    else:
        _, dependency, _ = MATRIX_DECODERS[cfg["decoder"]]
        dependencies[dependency] = version(dependency)
    if scorer.cnn:
        dependencies["torch"] = version("torch")
    receipt = {
        "schema": 2, "target": "closed_decoder_failure", "mode": point.receipt["visibility_mode"],
        "target_decoder": cfg["decoder"], "invalid_label_policy": "abort",
        "invalid_score_policy": "exclude nonfinite; retain finite partial scores",
        "point": point.receipt, "dependencies": dependencies,
        "inference_dem_sha256": scorer.model_sha, "execution": cfg["execution"],
        "score_direction": {name: (_online_scorers[name].direction if name in _online_scorers else
                                   "smaller" if name == "cnn" else "larger") for name in cfg["scorers"]},
        "checkpoint_sha256": _file_sha(cfg["checkpoint"]) if "checkpoint" in cfg else None,
        "rng_policy": "Stim raw DEM; SeedSequence(master_seed, physical raw DEM BLAKE2b, fixed chunk ID)",
        "candidate_model": ("uncorrelated graphlike; added logical node" if scorer.surface else
                            "unmerged raw mechanisms"),
        "decoder_parameters": {} if scorer.surface else json.loads(json.dumps(MATRIX_DECODERS[cfg["decoder"]][2])),
        "status_codes": {str(status.value): status.name.lower() for status in Status},
    }
    if scorer.custom:
        receipt["registered_scorers"] = {name: _online_scorers[name].implementation for name in scorer.custom}
    receipt["sample_id"] = digest(json.dumps([scorer.point.receipt["raw_dem_sha256"], cfg["execution"],
                                             version("stim")], sort_keys=True))
    return receipt


def _validate_or_write(path, receipt):
    if path.exists():
        require(json.loads(path.read_text()) == receipt, f"manifest differs at {path}")
    else:
        write_json(path, receipt)


def _dataset_chunk(dataset, path, point, scorer, task, metadata):
    data = dataset / path.name
    if data.exists():
        values, existing = read_shard(data)
        require(all(existing.get(k) == v for k, v in metadata.items()), "dataset shard identity mismatch")
        return values
    start = perf_counter()
    detectors, observables, _ = point.raw_dem.compile_sampler(seed=task.seed).sample(task.count)
    sampled = perf_counter()
    labels = scorer.labels(detectors, observables)
    columns = dict(labels, detector=detectors, observable=observables,
                   shot_id=np.arange(task.start, task.start + task.count, dtype=np.uint64))
    write_shard(data, columns, dict(metadata, sample_seconds=sampled - start,
                                   label_seconds=perf_counter() - sampled), 3)
    return columns


def run(config):
    point = load_prepared(config["prepared"])
    requested = config["circuit"]
    catalog = point.receipt["catalog"]
    require(requested["recipe"] == catalog["identity"]["recipe_id"]
            and all(catalog["parameters"].get(k) == v for k, v in requested["parameters"].items())
            and requested["terminal"] == point.receipt["terminal_protocol"]
            and requested.get("expected_terminal_qubits") == point.receipt["expected_terminal_qubits"]
            and requested.get("terminal_trailing_measurements", 0) == point.receipt["terminal_trailing_measurements"]
            and (requested.get("decision_measurements") if requested.get("decision_measurements") is not None else
                 point.receipt["terminal_measurements"]) == point.receipt["decision_measurements"],
            "configuration and prepared point differ")
    root, dataset = Path(config["output"]), Path(config["dataset"])
    root.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    with _run_lock(root), _run_lock(dataset):
        scorer = PairedScoring(config, point)
        receipt = _manifest(config, point, scorer)
        dataset_manifest = {key: receipt[key] for key in ("schema", "target", "target_decoder",
                            "invalid_label_policy", "inference_dem_sha256", "execution", "sample_id",
                            "rng_policy", "candidate_model", "decoder_parameters")}
        dataset_manifest["dependencies"] = {k: v for k, v in receipt["dependencies"].items() if k != "torch"}
        dataset_manifest["physical"] = {key: point.receipt[key] for key in
                                        ("circuit_sha256", "raw_dem_sha256", "observable_order")}
        _validate_or_write(dataset / "dataset.json", dataset_manifest)
        receipt["dataset"] = os.path.relpath(dataset, root)
        _validate_or_write(root / "window.json", receipt)
        for task in chunk_plan(str(point.raw_dem), config["execution"]):
            path = root / f"chunk-{task.id:08d}.npz.zst"
            metadata = dict(start=task.start, stop=task.start + task.count, seed=task.seed,
                            sample_id=receipt["sample_id"])
            rows = _dataset_chunk(dataset, path, point, scorer, task, metadata)
            if path.exists():
                _, existing = read_shard(path)
                require(all(existing.get(k) == v for k, v in metadata.items()), "committed shard identity mismatch")
                continue
            start = perf_counter()
            open_columns = scorer.open_scores(rows["detector"][:, point.visible])
            opened = perf_counter()
            closed_columns = scorer.closed_scores(rows["detector"])
            done = perf_counter()
            cols = dict(open_columns, **closed_columns)
            write_shard(path, cols, dict(metadata, open_seconds=opened - start, evaluation_seconds=done - opened), 3)
    return root


def dispatch(args):
    cfg = load_config(args.config)
    if args.command == "prepare-window":
        prepare(cfg["prepared"], **cfg["circuit"])
        return Path(cfg["prepared"])
    return run(cfg)
