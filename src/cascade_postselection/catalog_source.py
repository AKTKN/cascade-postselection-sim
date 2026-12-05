"""Prepare a catalog circuit once and replay its verified detector partition offline."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import stim

from .circuits import measurement_map
from .config import require
from .storage import write_json, write_text


IDEAL_Z = "ideal_terminal_z_diagnostic_v1"
SURFACE = "surface/rotated/stim-uniform"
RAW_DEM_OPTIONS = {
    "decompose_errors": False,
    "approximate_disjoint_errors": False,
    "allow_gauge_detectors": False,
}


def digest(payload):
    return sha256(str(payload).encode()).hexdigest()


@dataclass(frozen=True)
class PhysicalPoint:
    circuit: stim.Circuit
    raw_dem: stim.DetectorErrorModel
    visible: tuple[int, ...]
    hidden: tuple[int, ...]
    receipt: dict


def terminal_z(circuit, p):
    """Apply the archived surface Z endpoint edit and return its measurement cut."""
    instructions = list(circuit.flattened())
    final = max(i for i, inst in enumerate(instructions) if inst.num_measurements)
    measure = instructions[final]
    require(measure.name == "M" and not measure.gate_args_copy(),
            "expected a final transversal Stim Z measurement")
    require(all(inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE")
                for inst in instructions[final + 1:]), "unexpected operations after final Z measurement")
    removed = None
    if p:
        error = instructions[final - 1]
        require(error.name == "X_ERROR" and error.targets_copy() == measure.targets_copy()
                and error.gate_args_copy() == [p], "unexpected terminal X_ERROR pattern")
        removed = final - 1
    cutoff = circuit.num_measurements - measure.num_measurements
    result = stim.Circuit()
    for index, inst in enumerate(instructions):
        if index != removed:
            result.append(inst)
    return result, cutoff, removed


def _derive(bundle, terminal, decision_measurements, expected_terminal_qubits, terminal_trailing_measurements):
    metadata = bundle.metadata.to_dict()
    base = bundle.circuit
    terminal_index = None
    if terminal == IDEAL_Z:
        require(terminal_trailing_measurements == 0 and expected_terminal_qubits is None,
                "the archived surface transform derives its own terminal measurement")
        require(metadata["identity"]["recipe_id"] == SURFACE and metadata["parameters"]["memory_basis"] == "Z",
                f"{IDEAL_Z} requires the catalog Stim-uniform surface Z recipe")
        circuit, terminal_cut, terminal_index = terminal_z(base, metadata["parameters"]["p"])
    else:
        require(terminal == "native_terminal", "unknown terminal protocol")
        require(type(expected_terminal_qubits) is int and expected_terminal_qubits > 0,
                "native terminal requires expected_terminal_qubits")
        circuit = base
        require(type(terminal_trailing_measurements) is int and terminal_trailing_measurements >= 0,
                "terminal_trailing_measurements must be a nonnegative count")
        remaining = circuit.num_measurements
        for inst in reversed(list(circuit.flattened())):
            if inst.num_measurements and circuit.num_measurements - remaining == terminal_trailing_measurements:
                final = inst
                break
            remaining -= inst.num_measurements
        else:
            raise ValueError("declared terminal measurement does not align to a circuit instruction")
        require(final.name in ("M", "MX", "MY") and final.num_measurements == expected_terminal_qubits
                and all(target.is_qubit_target for target in final.targets_copy()),
                "native destructive measurement does not match the declared diagnostic size")
        terminal_cut = remaining - final.num_measurements
    cutoff = terminal_cut if decision_measurements is None else decision_measurements
    require(type(cutoff) is int and 0 <= cutoff <= terminal_cut,
            "decision measurement count enters the terminal diagnostic")
    mapping = measurement_map(circuit)
    terminal_width = expected_terminal_qubits or circuit.num_measurements - terminal_cut
    terminal_records = range(terminal_cut, terminal_cut + terminal_width)
    require(all(any(record in terminal_records for record in records) for records in mapping.observables),
            "declared terminal measurement must contribute to every native observable")
    visible = mapping.visible(cutoff)
    visible_set = set(visible)
    hidden = tuple(index for index in range(circuit.num_detectors) if index not in visible_set)
    require(bool(hidden), "open observation must hide at least one detector")
    raw = circuit.detector_error_model(**RAW_DEM_OPTIONS)
    receipt = {
        "schema": 1,
        "catalog": metadata,
        "catalog_circuit_sha256": digest(base),
        "circuit_sha256": digest(circuit),
        "stim_version": stim.__version__,
        "raw_dem_options": RAW_DEM_OPTIONS,
        "raw_dem_sha256": digest(raw),
        "terminal_protocol": terminal,
        "removed_instruction_index": terminal_index,
        "terminal_measurements": terminal_cut,
        "decision_measurements": cutoff,
        "visibility_mode": "endpoint_sweep" if cutoff == terminal_cut else "prefix_visibility",
        "expected_terminal_qubits": expected_terminal_qubits,
        "terminal_trailing_measurements": terminal_trailing_measurements,
        "visible_detectors": list(visible),
        "hidden_detectors": list(hidden),
        "detector_order": list(range(circuit.num_detectors)),
        "observable_order": list(range(circuit.num_observables)),
    }
    return PhysicalPoint(circuit, raw, visible, hidden, receipt)


def prepare(directory, recipe, parameters, *, terminal, decision_measurements=None,
            expected_terminal_qubits=None, terminal_trailing_measurements=0, offline=True):
    import qec_benchmark_catalog as qbc

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    catalog = qbc.Catalog.open(offline=offline)
    request = catalog.resolve(recipe, **parameters)
    bundle = catalog.materialize(request)
    require(isinstance(bundle, qbc.CircuitBundle), "window experiments require a physical CircuitBundle")
    checks = catalog.validate(bundle, strict_dem=True)
    require(all(check["status"] == "passed" for check in checks), "catalog validation failed")
    point = _derive(bundle, terminal, decision_measurements, expected_terminal_qubits, terminal_trailing_measurements)
    receipt = dict(point.receipt, catalog_checks=checks)
    if (root / "point.json").exists():
        require(json.loads((root / "point.json").read_text()) == receipt,
                "preparation directory belongs to a different point")
        return load_prepared(root)
    bundle.export(root / "catalog")
    write_text(root / "physical.stim", str(point.circuit))
    write_text(root / "raw.dem", str(point.raw_dem))
    write_json(root / "point.json", receipt)
    return load_prepared(root)


def load_prepared(directory):
    import qec_benchmark_catalog as qbc

    root = Path(directory)
    receipt = json.loads((root / "point.json").read_text())
    bundle = qbc.Catalog.open(offline=True).load_lock(root / "catalog/lock.json")
    point = _derive(bundle, receipt["terminal_protocol"], receipt["decision_measurements"],
                    receipt["expected_terminal_qubits"], receipt["terminal_trailing_measurements"])
    require(dict(point.receipt, catalog_checks=receipt["catalog_checks"]) == receipt,
            "prepared point metadata or derivation differs from its catalog lock")
    for name, expected in (("physical.stim", point.circuit), ("raw.dem", point.raw_dem)):
        require((root / name).read_text() == str(expected), f"prepared {name} failed verification")
    return PhysicalPoint(point.circuit, point.raw_dem, point.visible, point.hidden, receipt)
