"""Bounded CPU retraining on the selected legacy case-control records."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from cascade_decoder.open_window.training import risk_loss

from .catalog_source import load_prepared
from .config import require
from .open_window import CNN, _file_sha, _run_lock
from .storage import atomic_writer, write_json


def _read_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


class CaseControl:
    def __init__(self, directory, expected_split):
        root = Path(directory)
        meta = json.loads((root / "selection_metadata.json").read_text())
        require(meta["source_split"] == expected_split, "case-control split differs from its assigned role")
        names = ["selection_metadata.json", "selection.npz",
                 "prior.npz" if expected_split == "train" else "scores.npz"]
        self.metadata = meta
        self.selection = _read_arrays(root / names[1])
        self.features = _read_arrays(root / names[2])
        failures = self.selection["failure"]
        weights = self.selection["weight"]
        n = len(failures)
        require(np.all((failures == 0) | (failures == 1)) and int(failures.sum()) == meta["physical_failures"]
                and np.all(np.isfinite(weights) & (weights > 0))
                and np.allclose(weights, 1 / self.selection["inclusion_probability"], rtol=1e-8, atol=1e-12)
                and np.isclose(weights.sum(), meta["physical_shots"], rtol=1e-10)
                and np.all(weights[failures.astype(bool)] == 1)
                and all(len(value) == n for value in self.features.values())
                and np.unique(self.selection["source_global_row_id"]).size == n,
                "case-control weights, IDs or features are inconsistent")
        self.failure = failures.astype(bool)
        self.groups = tuple(np.flatnonzero(self.failure == yes) for yes in (False, True))
        self.mismatch = None
        if (root / "hidden_mismatch_labels.npz").is_file():
            names.append("hidden_mismatch_labels.npz")
            aux = _read_arrays(root / names[-1])
            require(np.array_equal(aux["source_global_row_id"], self.selection["source_global_row_id"]),
                    "mismatch label sidecar has different row IDs")
            self.mismatch = aux["hidden_mismatch"]
        self.fingerprint = {name: _file_sha(root / name) for name in names}

    def batch(self, predictor, rng, size):
        groups = [group for group in self.groups if len(group)]
        indices = [rng.choice(group, size=size // len(groups) + (i < size % len(groups)), replace=True)
                   for i, group in enumerate(groups)]
        weight = self.selection["weight"]
        # Correct both the archived inclusion probabilities and this minibatch's
        # class-balanced draws. Each nonempty group estimates its original mass.
        importance = np.concatenate([weight[idx] * (len(group) / len(idx))
                                     for group, idx in zip(groups, indices)])
        importance = importance / importance.sum()
        joined = np.concatenate(indices)
        source = predictor.inputs
        bits = np.unpackbits(self.selection["visible_packed"][joined], axis=1, count=len(source.visible),
                             bitorder="little")
        kwargs = {}
        if predictor.architecture != "temporal_channels":
            packed = self.features["root_hidden"][joined].astype(np.uint64)
            hidden = ((packed[:, None] >> np.arange(len(source.hidden), dtype=np.uint64)) & 1).astype(bool)
            kwargs = dict(virtual_gap=self.features["virtual_gap"][joined],
                          root_weight=self.features["root_weight"][joined], virtual_hidden=hidden)
        batch = (source.tokens(bits), source.context(len(bits), **kwargs), self.failure[joined],
                 importance.astype(np.float32))
        return tuple(torch.from_numpy(value) for value in batch), (
            None if self.mismatch is None else torch.from_numpy(self.mismatch[joined]))


def _config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    require(isinstance(cfg, dict) and set(cfg) == {"checkpoint", "directory", "points", "batch", "steps", "seed", "lr"},
            "expected checkpoint, directory, points, batch, steps, seed, lr")
    require(type(cfg["steps"]) is int and cfg["steps"] > 0 and type(cfg["batch"]) is int and cfg["batch"] >= 2
            and type(cfg["seed"]) is int and 0 <= cfg["seed"] < 2**63
            and type(cfg["lr"]) in (float, int) and np.isfinite(cfg["lr"]) and cfg["lr"] > 0,
            "invalid training steps, batch, seed or learning rate")
    require(isinstance(cfg["points"], list) and cfg["points"], "a training recipe needs point selections")
    for key in ("checkpoint", "directory"):
        cfg[key] = (path.parent / cfg[key]).resolve()
    for condition in cfg["points"]:
        require(isinstance(condition, dict) and set(condition) == {"prepared", "train", "valid"},
                "each training condition requires prepared, train and valid directories")
        for key in condition:
            condition[key] = (path.parent / condition[key]).resolve()
    return cfg


def train(path):
    cfg = _config(path)
    root = cfg["directory"]
    root.mkdir(parents=True, exist_ok=True)
    receipt = {k: cfg[k] for k in ("batch", "seed", "lr")}
    receipt["initial_checkpoint"] = _file_sha(cfg["checkpoint"])
    receipt["points"] = []
    conditions = []
    for setting in cfg["points"]:
        point = load_prepared(setting["prepared"])
        predictor = CNN(point, cfg["checkpoint"])
        train_set, valid_set = (CaseControl(setting[k], k) for k in ("train", "valid"))
        require(all(data.metadata["circuit_sha256"] == point.receipt["circuit_sha256"]
                    for data in (train_set, valid_set)), "selected data do not match prepared circuit")
        require(predictor.architecture != "joint_virtual_residual" or train_set.mismatch is not None,
                "joint training requires an aligned training mismatch sidecar")
        conditions.append((predictor, train_set, valid_set))
        receipt["points"].append(dict(circuit=point.receipt["circuit_sha256"], train=train_set.fingerprint,
                                      valid=valid_set.fingerprint))
    receipt["architecture"] = conditions[0][0].architecture
    model = conditions[0][0].model
    for predictor, _, _ in conditions:
        predictor.model = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    fingerprint = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    state_path = root / "last.pt"
    with _run_lock(root):
        step = 0
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            require(state["identity"] == fingerprint, "training resume identity differs")
            model.load_state_dict(state["state_dict"])
            optimizer.load_state_dict(state["optimizer"])
            step = state["step"]
            require(step <= cfg["steps"], "requested final step precedes saved checkpoint")
            if step == cfg["steps"] and (root / f"training-step-{step:08}.json").is_file():
                return state_path
        model.train()
        losses = []
        for step in range(step + 1, cfg["steps"] + 1):
            rng = np.random.default_rng([cfg["seed"], step])
            torch.manual_seed(int(rng.integers(0, 2**63)))
            predictor, dataset, _ = conditions[rng.integers(len(conditions))]
            (tokens, context, failures, weights), mismatch = dataset.batch(predictor, rng, cfg["batch"])
            optimizer.zero_grad(set_to_none=True)
            loss = risk_loss(model(tokens, context), failures, weights, mismatch=mismatch)
            require(bool(torch.isfinite(loss)), f"nonfinite training loss at step {step}")
            loss.backward()
            optimizer.step()
            losses.append({"step": step, "loss": float(loss.detach())})
            checkpoint = {"architecture": predictor.architecture, "config": model.configuration(),
                          "hidden_coords": getattr(model, "backbone", model).hidden_coords.tolist(),
                          "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "identity": fingerprint, "step": step}
            with atomic_writer(state_path) as stream:
                torch.save(checkpoint, stream)
        validation = []
        model.eval()
        with torch.inference_mode():
            for i, (predictor, _, data) in enumerate(conditions):
                rng = np.random.default_rng([cfg["seed"], i, 68419])
                (tokens, context, failures, weights), _ = data.batch(predictor, rng, max(256, cfg["batch"]))
                validation.append(float(risk_loss({"risk_logit": model(tokens, context)["risk_logit"]},
                                                   failures, weights)))
        write_json(root / f"training-step-{cfg['steps']:08}.json",
                   dict(receipt=receipt, optimization=losses, validation_weighted_bce=validation,
                        validation_draws_per_point=max(256, cfg["batch"]), checkpoint_sha256=_file_sha(state_path)))
    return state_path
