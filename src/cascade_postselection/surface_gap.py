"""Surface MWPM class constraints from the author's archive e669a2b (2026-12-04)."""

from dataclasses import dataclass

import numpy as np
import pymatching
from scipy import sparse
import stim


@dataclass(frozen=True)
class VirtualScores:
    gap: np.ndarray
    root_weight: np.ndarray
    hidden: np.ndarray
    logical: np.ndarray
    calls: np.ndarray


class SurfaceGap:
    """Track hidden parity by freeing explicit full-graph nodes, with no remerge."""

    def __init__(self, dem, visible, hidden):
        if dem.num_observables != 1:
            raise ValueError("surface matching requires one native observable")
        self.detectors = n = dem.num_detectors
        self.visible = np.asarray(visible, dtype=int)
        self.hidden = np.asarray(hidden, dtype=int)
        transformed = stim.DetectorErrorModel()
        logical = stim.target_relative_detector_id(n)
        for instruction in dem.flattened():
            if instruction.type == "error":
                if any(len(group) > 2 for group in instruction.target_groups()):
                    raise ValueError("logical parity cannot be represented as a matching node")
                transformed.append("error", instruction.args_copy(),
                                   [logical if t.is_logical_observable_id() else t
                                    for t in instruction.targets_copy()])
            elif instruction.type == "detector":
                transformed.append(instruction)
        transformed.append("detector", [], [logical])
        source = pymatching.Matching.from_detector_error_model(transformed)
        labels = {int(row): i + 1 for i, row in enumerate(self.hidden)}
        labels[n] = 0
        self.full = pymatching.Matching()
        self.open = pymatching.Matching()
        entries, weights = [], []
        for i, (left, right, edge) in enumerate(source.edges()):
            weights.append(edge["weight"])
            entries.append((left, i))
            if right is not None:
                entries.append((right, i))
            for matching in (self.full, self.open):
                if right is None:
                    matching.add_boundary_edge(left, fault_ids={i}, weight=weights[-1])
                else:
                    matching.add_edge(left, right, fault_ids={i}, weight=weights[-1])
        self.open.set_boundary_nodes(set(labels) | set(source.boundary))
        self.weights = np.asarray(weights)
        rows, columns = zip(*entries) if entries else ([], [])
        self.parities = sparse.csr_matrix((np.ones(len(entries), dtype=np.uint8), (rows, columns)),
                                          shape=(n + 1, len(weights)))

    @staticmethod
    def _batch(bits, width):
        array = np.asarray(bits)
        if array.ndim != 2 or array.shape[1] != width or np.any((array != 0) & (array != 1)):
            raise ValueError(f"expected binary syndrome rows with width {width}")
        return array.astype(np.uint8)

    def _solve(self, matcher, inputs, verify):
        corrections, cost = matcher.decode_batch(inputs, return_weights=True)
        syndrome = (self.parities @ corrections.T).T & 1
        if (not np.array_equal(syndrome[:, verify], inputs[:, verify])
                or not np.allclose(cost, corrections @ self.weights, atol=2e-5, rtol=1e-10)):
            raise RuntimeError("surface matching returned inconsistent parity or original edge cost")
        return syndrome, cost

    def class_weights(self, full):
        full = self._batch(full, self.detectors)
        inputs = np.repeat(np.column_stack([full, np.zeros(len(full), dtype=np.uint8)]), 2, axis=0)
        inputs[1::2, -1] = 1
        _, costs = self._solve(self.full, inputs, slice(None))
        return costs.reshape(-1, 2)

    def virtual(self, bits):
        bits = self._batch(bits, len(self.visible))
        inputs = np.zeros((len(bits), self.detectors + 1), dtype=np.uint8)
        inputs[:, self.visible] = bits
        root, root_weight = self._solve(self.open, inputs, self.visible)
        costs = self.class_weights(root[:, :-1])
        logical = root[:, -1]
        if not np.allclose(costs[np.arange(len(bits)), logical], root_weight, atol=2e-5, rtol=1e-10):
            raise RuntimeError("open-root and fixed-sector cost differ")
        return VirtualScores(np.abs(costs[:, 1] - costs[:, 0]), root_weight,
                             root[:, self.hidden].astype(bool), logical.astype(bool), np.full(len(bits), 3))

    def closed(self, full):
        costs = self.class_weights(full)
        return np.abs(costs[:, 1] - costs[:, 0])
