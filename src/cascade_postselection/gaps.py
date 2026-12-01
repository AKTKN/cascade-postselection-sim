"""Class-constrained minimum weights for a one-observable graphlike DEM."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Mechanism:
    detectors: tuple[int, ...]
    logical: int
    probability: float


def graphlike_mechanisms(dem):
    """Split Stim ^ components, ignore their correlations, and XOR identical full columns."""
    if dem.num_observables != 1:
        raise ValueError("the constrained matching baseline requires exactly one logical observable")
    probabilities = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p, = inst.args_copy()
        components = [set()]
        for target in inst.targets_copy():
            if target.is_separator():
                components.append(set())
            else:
                components[-1].symmetric_difference_update({target})
        for component in components:
            detectors = tuple(sorted(t.val for t in component if t.is_relative_detector_id()))
            logical = int(any(t.is_logical_observable_id() for t in component))
            if len(detectors) > 2:
                raise ValueError("matching gap requires a graphlike decomposition")
            if p and (detectors or logical):
                key = detectors, logical
                old = probabilities.get(key, 0.0)
                probabilities[key] = old * (1 - p) + (1 - old) * p
    return tuple(Mechanism(*key, p) for key, p in probabilities.items())


def project_mechanisms(columns, detector_ids):
    """Remove hidden detector constraints while preserving the class action of each column."""
    index = {value: row for row, value in enumerate(detector_ids)}
    if len(index) != len(detector_ids):
        raise ValueError("projected detector IDs must be unique")
    result = []
    for column in columns:
        detectors = tuple(index[i] for i in column.detectors if i in index)
        if detectors or column.logical:
            result.append(Mechanism(detectors, column.logical, column.probability))
    return tuple(result)


class ConstrainedGap:
    """Minimize sum(log((1-p)/p)*x) with projected syndrome and logical parity fixed.

    Binary mechanism choices and integer slack variables encode parity exactly.
    MILP keeps parallel edges and logical-only mechanisms distinct.
    """

    def __init__(self, columns, detector_count):
        self.detector_count = detector_count
        rows, cols, pivots = [], [], {}
        n = len(columns)
        self.both_classes = False
        probability = np.asarray([m.probability for m in columns], dtype=np.float64)
        deterministic = probability == 1
        for j, column in enumerate(columns):
            indices = (*column.detectors, detector_count) if column.logical else column.detectors
            rows.extend(indices)
            cols.extend([j] * len(indices))
            if deterministic[j]:
                continue
            bits = (sum(1 << (i + 1) for i in column.detectors) | column.logical)
            while bits:
                if bits == 1:
                    self.both_classes = True
                    break
                high = bits.bit_length() - 1
                if high not in pivots:
                    pivots[high] = bits
                    break
                bits ^= pivots[high]
        nrows = detector_count + 1
        matrix = sparse.csc_array((np.ones(len(rows)), (rows, cols)), shape=(nrows, n))
        degrees = np.asarray(matrix.sum(axis=1)).ravel()
        self.matrix = sparse.hstack([matrix, -2 * sparse.eye(nrows)], format="csc")
        self.weights = np.zeros(n, dtype=np.float64)
        p = probability[~deterministic]
        self.weights[~deterministic] = np.log1p(-p) - np.log(p)
        self.objective = np.r_[self.weights, np.zeros(nrows)]
        self.bounds = Bounds(np.r_[deterministic, np.zeros(nrows)], np.r_[np.ones(n), degrees // 2])
        self.integrality = np.ones(n + nrows, dtype=np.uint8)

    def class_weights(self, syndrome):
        syndrome = np.asarray(syndrome)
        if syndrome.shape != (self.detector_count,) or np.any((syndrome != 0) & (syndrome != 1)):
            raise ValueError("syndrome must be one binary value per constrained detector")
        result = []
        for logical in (0, 1):
            rhs = np.r_[syndrome, logical]
            solved = milp(self.objective, integrality=self.integrality, bounds=self.bounds,
                          constraints=LinearConstraint(self.matrix, rhs, rhs), options={"mip_rel_gap": 0})
            if solved.status == 2:
                result.append(np.inf)
            elif solved.success:
                chosen = solved.x.round()
                if not np.array_equal(self.matrix @ chosen, rhs):
                    raise RuntimeError("matching solver returned an invalid parity assignment")
                result.append(float(self.weights @ chosen[:len(self.weights)]))
            else:
                raise RuntimeError(f"class-constrained matching failed: {solved.message}")
        return np.asarray(result, dtype=np.float64)

    def signed_batch(self, detections):
        if not self.both_classes:
            raise ValueError("the graphlike model does not admit both classes at fixed syndrome")
        if detections.ndim != 2 or detections.shape[1] != self.detector_count:
            raise ValueError("detector columns do not match the constrained graph")
        if not len(detections):
            return np.empty(0, dtype=np.float64)
        syndromes, inverse = np.unique(detections, axis=0, return_inverse=True)
        weights = np.array([self.class_weights(x) for x in syndromes])
        if not np.all(np.isfinite(weights)):
            raise ValueError("a sampled syndrome is outside the selected graphlike model")
        return (weights[:, 1] - weights[:, 0])[inverse]
