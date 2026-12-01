"""Physical circuit adapters and static measurement availability."""

from dataclasses import dataclass

import numpy as np
import stim

from .config import OPEN, require


@dataclass(frozen=True)
class MeasurementMap:
    detectors: tuple[tuple[int, ...], ...]
    observables: tuple[tuple[int, ...], ...]
    count: int

    def visible(self, cutoff):
        """Indices of detectors with every record below the exclusive cutoff."""
        require(type(cutoff) is int and 0 <= cutoff <= self.count, "measurement cutoff is outside the circuit")
        return tuple(i for i, records in enumerate(self.detectors) if all(r < cutoff for r in records))


def measurement_map(circuit):
    detectors, observables = [], [[] for _ in range(circuit.num_observables)]
    measured = 0
    for inst in circuit.flattened():
        if inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            records = tuple(measured + t.value for t in inst.targets_copy() if t.is_measurement_record_target)
            require(all(0 <= r < measured for r in records), f"invalid record reference in {inst}")
            if inst.name == "DETECTOR":
                detectors.append(records)
            else:
                observables[int(inst.gate_args_copy()[0])].extend(records)
        measured += inst.num_measurements
    return MeasurementMap(tuple(detectors), tuple(map(tuple, observables)), measured)


@dataclass(frozen=True)
class CircuitProfile:
    circuit: stim.Circuit
    measurement_map: MeasurementMap
    available_measurements: int
    visible_detectors: tuple[int, ...]
    decision_measurements: int
    available_syndrome_rounds: int
    terminal_convention: str
    target: str

    def metadata(self):
        return {
            "detectors": self.circuit.num_detectors,
            "observables": self.circuit.num_observables,
            "observable_order": list(range(self.circuit.num_observables)),
            "measurements": self.measurement_map.count,
            "maximum_available_measurements": self.available_measurements,
            "decision_measurements": self.decision_measurements,
            "observed_detectors": list(self.visible_detectors),
            "available_syndrome_rounds": self.available_syndrome_rounds,
            "terminal_convention": self.terminal_convention,
            "target": self.target,
        }


def _surface_generated(c):
    p = c["p"]
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{c['basis'].lower()}",
        distance=c["distance"], rounds=c["rounds"],
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p,
    )


def build_circuit(config):
    """Return the physical memory circuit and its measurement-derived open view."""
    c, o = config["circuit"], config["observation"]
    d, rounds = c["distance"], c["rounds"]
    provider = c["provider"]
    records_per_round = d * d - 1 if c["code"] == "surface" else 72
    data_count = d * d if c["code"] == "surface" else 72
    if provider == "stim_rotated":
        circuit = _surface_generated(c)
        physical_rounds = rounds
        terminal = "Native Stim data readout with measurement flips at p"
    elif provider == "cascade_surface":
        from cascade_decoder import reference_surface
        circuit = reference_surface(d, c["p"])
        physical_rounds = rounds - 1
        terminal = "Ideal final syndrome round and ideal transversal X readout"
    elif provider == "cascade_bb72":
        from cascade_decoder import reference_bb72
        circuit = reference_bb72(c["resource"], c["p"], c["noise"])
        physical_rounds = rounds
        terminal = ("Native noisy transversal X readout with depolarization and measurement flips"
                    if c["noise"] == "depspam_fm" else "Native ideal transversal X readout")
    else:
        circuit = stim.Circuit.from_file(c["resource"])
        physical_rounds = c["visible_rounds"]
        terminal = "External circuit with caller-declared observable and terminal convention"
    mapping = measurement_map(circuit)
    require(circuit.num_observables == (1 if c["code"] == "surface" else 12),
            "circuit has the wrong number of native observables")
    if provider != "stim_file":
        require(mapping.count == rounds * records_per_round + data_count,
                "reference circuit measurement counts do not match the configured geometry")
    max_available = physical_rounds * records_per_round
    cutoff = o["decision_measurements"]
    visible_rounds = c["visible_rounds"]
    if visible_rounds is not None:
        require(visible_rounds <= physical_rounds, "visible_rounds enters the terminal diagnostic suffix")
        max_available = visible_rounds * records_per_round
    cutoff = max_available if cutoff is None else cutoff
    require(cutoff <= max_available, "decision_measurements enters the terminal diagnostic suffix")
    visible = mapping.visible(cutoff)
    if o["visible_detectors"] is not None:
        require(set(o["visible_detectors"]).issubset(visible), "visible_detectors includes unavailable detector records")
        visible = tuple(o["visible_detectors"])
    if OPEN in o["views"]:
        require(len(visible) < circuit.num_detectors, "open view must exclude at least one detector")
    target = f"Native {c['basis']}-memory observable flips in Stim order, including {terminal.lower()}"
    return CircuitProfile(circuit, mapping, max_available, visible, cutoff, cutoff // records_per_round, terminal, target)


def decoder_geometry(config, profile):
    """Produce the decoder's static grid without consulting sampled values."""
    from cascade_decoder import SurfaceGeometry, bb72_geometry, surface_geometry
    c = config["circuit"]
    if c["provider"] == "cascade_bb72":
        return bb72_geometry(c["resource"])
    if c["provider"] == "cascade_surface":
        return surface_geometry(c["distance"])
    require(c["code"] == "surface", "BB72 geometry requires the pinned Relay reference")
    circuit, mapping = profile.circuit, profile.measurement_map
    d, rounds = c["distance"], c["rounds"]
    detector_coordinates = circuit.get_detector_coordinates()
    coords = np.array([detector_coordinates[j][:3] for j in range(circuit.num_detectors)])
    require(coords.shape == (circuit.num_detectors, 3) and np.all(coords == coords.astype(int)),
            "surface detectors must have integral Stim (x, y, time) coordinates")
    x, y, t = coords.astype(int).T
    require(np.all((x % 2 == 0) & (y % 2 == 0)), "expected the rotated Stim check grid")
    i, j = y // 2, x // 2
    t0 = t == 0
    parity = (i + j) % 2
    require(np.any(t0) and np.unique(parity[t0]).size == 1, "first layer must contain one check type")
    memory_parity = parity[t0][0]
    typ = ((parity == memory_parity) != (c["basis"] == "X")).astype(int)
    qubit_coordinates = circuit.get_final_qubit_coordinates()
    measurement_qubits = []
    for inst in circuit.flattened():
        if inst.num_measurements:
            targets = inst.targets_copy()
            require(len(targets) == inst.num_measurements and all(q.is_qubit_target for q in targets),
                    "coordinate-based surface layout requires single-qubit measurement locations")
            measurement_qubits.extend(q.value for q in targets)
    require(all(r >= mapping.count - d * d for r in mapping.observables[0]),
            "surface memory support must use terminal data measurements")
    support = []
    for record in mapping.observables[0]:
        xy = qubit_coordinates.get(measurement_qubits[record], [])
        require(len(xy) >= 2 and all(v % 2 == 1 for v in xy[:2]),
                "expected the rotated Stim data grid")
        support.append((int(xy[1]) // 2, int(xy[0]) // 2))
    require(len(support) == d and len(set(support)) == d, "native observable must be a distance-length line")
    return SurfaceGeometry(d, rounds, t, typ, i, j, np.asarray(support))
