from pathlib import Path

import numpy as np
import pytest
import stim
import torch

from cascade_postselection.circuits import build_circuit, decoder_geometry, measurement_map
from cascade_postselection.config import CLOSED, OPEN, load_config
from cascade_postselection.decoders import PairedInference


ROOT = Path(__file__).resolve().parents[1]


def test_yaml_schema_resolves_paths_and_rejects_errors(tmp_path):
    path = tmp_path / "config.yaml"
    config = 'name: surface\nprofile: test\noutput: {directory: relative}\n'
    path.write_text(config)
    loaded = load_config(path)
    assert loaded["output"]["directory"] == str(tmp_path / "relative")
    assert loaded["decoder"]["device"] == "cpu"
    for invalid in ("execution: {shots: true}", "decoder: {backnd: torch}",
                    "observation: {visible_detectors: [2, 1]}", "circuit: {p: .nan}",
                    "analysis: {acceptance: [0]}", "observation: {policy: zero}"):
        path.write_text(config + invalid)
        with pytest.raises(ValueError):
            load_config(path)


def test_actual_measurement_dependencies_repeats_and_mpp():
    circuit = stim.Circuit("""
      R 0 1
      MPP Z0*Z1 Z1
      DETECTOR rec[-1]
      REPEAT 2 {
        M 0
        DETECTOR rec[-1] rec[-3]
      }
      OBSERVABLE_INCLUDE(0) rec[-4] rec[-1]
    """)
    mapping = measurement_map(circuit)
    assert mapping.detectors == ((1,), (2, 0), (3, 1))
    assert mapping.observables == ((0, 3),)
    assert mapping.count == circuit.num_measurements == 4
    assert mapping.visible(2) == (0,)
    assert mapping.visible(3) == (0, 1)


def test_surface_legacy_excludes_ideal_syndrome_and_data_readout():
    config = load_config(ROOT / "configs/paired_open_closed_surface.yaml")
    profile = build_circuit(config)
    geo = decoder_geometry(config, profile)
    assert profile.available_syndrome_rounds == 12
    assert profile.decision_measurements == 12 * 168
    mapped = profile.measurement_map
    assert mapped.count == 13 * 168 + 169
    visible = profile.visible_detectors
    assert visible == tuple(np.flatnonzero(geo.t < 12))
    hidden_syndrome = np.flatnonzero(geo.t == 12)
    terminal = np.flatnonzero(geo.t == 13)
    assert len(hidden_syndrome) == 168 and len(terminal) == 84
    assert all(12 * 168 <= max(mapped.detectors[i]) < 13 * 168 for i in hidden_syndrome)
    assert all(max(mapped.detectors[i]) >= 13 * 168 for i in terminal)
    assert all(r >= 13 * 168 for r in mapped.observables[0])
    measured = 0
    after_last_noisy_records = []
    for inst in profile.circuit.flattened():
        if measured >= profile.decision_measurements:
            after_last_noisy_records.append(inst)
        measured += inst.num_measurements
    trailing_idle, *ideal_diagnostics = after_last_noisy_records
    assert trailing_idle.name == "DEPOLARIZE1" and trailing_idle.num_measurements == 0
    assert not any(i.gate_args_copy() and stim.gate_data(i.name).is_noisy_gate for i in ideal_diagnostics)
    config["observation"]["decision_measurements"] = 13 * 168
    with pytest.raises(ValueError, match="terminal diagnostic"):
        build_circuit(config)


def test_bb72_explicit_native_terminal_conventions():
    config = load_config(ROOT / "configs/paired_open_closed_bb72.yaml")
    if not Path(config["circuit"]["resource"]).exists():
        pytest.skip("prepare the pinned Relay BB72 circuit")
    fitted = build_circuit(config)
    config["circuit"]["noise"] = "uniform"
    uniform = build_circuit(config)
    assert fitted.measurement_map == uniform.measurement_map
    assert fitted.visible_detectors == uniform.visible_detectors
    assert len(fitted.visible_detectors) == 396
    assert fitted.decision_measurements == 432
    assert fitted.available_syndrome_rounds == 6
    assert all(min(records) >= 432 for records in fitted.measurement_map.observables)
    for profile, terminal_is_noisy in [(fitted, True), (uniform, False)]:
        measured = 0
        final = []
        for inst in profile.circuit.flattened():
            if measured >= 432 and inst.num_measurements:
                final.append(inst)
            measured += inst.num_measurements
        assert sum(x.num_measurements for x in final) == 72
        assert all(bool(x.gate_args_copy()) == terminal_is_noisy for x in final)


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_declared_visible_ids_and_surface_layout(make_config, basis):
    cfg = make_config(circuit={"basis": basis}, observation={"visible_detectors": [0, 2], "decision_measurements": 8})
    profile = build_circuit(cfg)
    assert profile.visible_detectors == (0, 2)
    geo = decoder_geometry(cfg, profile)
    assert np.all(geo.typ[geo.t == 0] == int(basis == "Z"))
    cfg["observation"]["visible_detectors"] = [profile.circuit.num_detectors - 1]
    with pytest.raises(ValueError, match="unavailable"):
        build_circuit(cfg)


def test_hidden_values_cannot_affect_open_predictions_or_scores(make_config):
    config = make_config(observation={"views": [OPEN]}, baselines=("mwpm_gap",))
    profile = build_circuit(config)
    infer = PairedInference(config, profile)
    with torch.no_grad():
        infer.decoder.model.mlp2.weight.normal_()
    detections, labels = profile.circuit.compile_detector_sampler(seed=219).sample(16, separate_observables=True)
    hidden = sorted(set(range(detections.shape[1])) - set(profile.visible_detectors))
    changed = detections.copy()
    changed[:, hidden] ^= True
    first, *_ = infer(detections, labels)
    second, *_ = infer(changed, ~labels)
    assert np.ptp(first[f"{OPEN}.logical_logits"]) > 0
    for name in first:
        if name != "labels" and not name.endswith("failure") and not name.endswith("failures"):
            np.testing.assert_array_equal(first[name], second[name])
    assert np.all(first[f"{OPEN}.observable_failures"] != second[f"{OPEN}.observable_failures"])
    assert f"{OPEN}.open_naive_mwpm_gap.mwpm_gap_signed" in first
    assert not any(name.startswith(CLOSED) for name in first)
