"""Paired inference and evaluation with an explicit open-input projection."""

import time

import numpy as np

from .circuits import decoder_geometry
from .config import CLOSED, OPEN, require


class PairedInference:
    def __init__(self, config, profile):
        import torch
        from cascade_decoder import ObservationSpec, build_decoder, load_decoder

        self.options = opts = config["decoder"]
        self.views = config["observation"]["views"]
        self.batch_size = config["execution"]["batch_size"]
        torch.set_num_threads(config["execution"]["threads"])
        circuit_config = config["circuit"]
        if opts["checkpoint"]:
            require(circuit_config["provider"] in ("cascade_surface", "cascade_bb72"),
                    "released checkpoints require the native Cascade circuit layout")
        geometry = decoder_geometry(config, profile)
        settings = dict(geometry=geometry, device=opts["device"], backend=opts["backend"], precision=opts["precision"])
        if opts["checkpoint"]:
            self.decoder = load_decoder(opts["checkpoint"], weights=opts["weights"], **settings)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(opts["seed"])
                self.decoder = build_decoder(dict(H=opts["H"], L=opts["L"]), **settings)
        caps = self.decoder.capabilities
        require(caps.detector_count == profile.circuit.num_detectors and caps.observable_count == profile.circuit.num_observables,
                "the decoder geometry does not match physical circuit detector and observable counts")
        self.visible = np.asarray(profile.visible_detectors, dtype=np.intp)
        self.observation = ObservationSpec(profile.visible_detectors)
        self.matcher = None
        self.gaps = {}
        self.unavailable = []
        if caps.observable_count != 1 and "bit_error_probability" in opts["soft_outputs"]:
            self.unavailable.append("bit_error_probability output is available for one-observable Cascade models")
        requested = opts["baselines"]
        if not requested:
            return
        if config["circuit"]["code"] != "surface":
            self.unavailable.append("BB72 does not support the surface graphlike MWPM baselines")
            return
        dem = profile.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        if "mwpm" in requested and CLOSED in self.views:
            from pymatching import Matching
            self.matcher = Matching.from_detector_error_model(dem)
            self.matcher.ensure_num_fault_ids(caps.observable_count)
        if "mwpm" in requested and OPEN in self.views:
            self.unavailable.append("Plain PyMatching is a closed baseline. The open class-constrained baseline is mwpm_gap.")
        if "mwpm_gap" in requested:
            from .gaps import ConstrainedGap, graphlike_mechanisms, project_mechanisms
            columns = graphlike_mechanisms(dem)
            for view in self.views:
                if view == OPEN:
                    baseline = ConstrainedGap(project_mechanisms(columns, profile.visible_detectors), len(self.visible))
                else:
                    baseline = ConstrainedGap(columns, caps.detector_count)
                if baseline.both_classes:
                    self.gaps[view] = baseline
                else:
                    self.unavailable.append(f"{view} matching gap cannot attain both logical classes at fixed syndrome")

    @staticmethod
    def _evaluate(columns, base, predictions, labels):
        failures = predictions != labels
        columns[f"{base}.logical_predictions"] = predictions.astype(bool)
        columns[f"{base}.observable_failures"] = failures
        columns[f"{base}.block_failure"] = failures.any(axis=1)

    def __call__(self, detections, labels):
        caps = self.decoder.capabilities
        require(labels.shape == (len(detections), caps.observable_count),
                "native labels do not match the batch or observable order")
        columns = {"labels": labels}
        visible = detections[:, self.visible] if OPEN in self.views else None
        start = time.perf_counter()
        for view in self.views:
            if view == OPEN:
                result = self.decoder.predict(visible, self.observation, batch_size=self.batch_size)
            else:
                result = self.decoder.predict(detections, batch_size=self.batch_size)
            self._evaluate(columns, view, result.logical_predictions, labels)
            columns[f"{view}.logical_logits"] = result.logical_logits
            if not np.all(np.isfinite(result.logical_logits)):
                raise ValueError(f"nonfinite logits from {view}")
            for name in self.options["soft_outputs"]:
                if name in result.scores:
                    columns[f"{view}.{name}"] = result.scores[name]
        inference_seconds = time.perf_counter() - start
        if self.matcher is not None:
            self._evaluate(columns, f"{CLOSED}.mwpm", self.matcher.decode_batch(detections), labels)
        for view, baseline in self.gaps.items():
            signed = baseline.signed_batch(visible if view == OPEN else detections)
            name = f"{OPEN}.open_naive_mwpm_gap" if view == OPEN else view
            columns[f"{name}.mwpm_gap_signed"] = signed
            columns[f"{name}.mwpm_gap_abs"] = np.abs(signed)
            self._evaluate(columns, f"{name}.constrained_mwpm", (signed < 0)[:, None], labels)
        return columns, inference_seconds, time.perf_counter() - start - inference_seconds
