"""Virtual closure on full DEM mechanisms and heuristic forced logical classes.

The appended-row construction and class pooling follow Wills et al.
(arXiv:2605.20346v2) and decoder-confidence (92e71aec). Mechanisms keep
their full detector and observable signatures, even under projection.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Protocol

import numpy as np
from scipy import sparse
import stim


class Status(IntEnum):
    OK = 0
    ROOT_FAILED = 1
    BASE_FAILED = 2
    NO_COMPETITOR = 3
    PARTIAL = 4


@dataclass(frozen=True)
class MechanismModel:
    checks: sparse.csr_matrix
    observables: sparse.csr_matrix
    priors: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_dem(cls, dem):
        detectors, observables, priors = [], [], []
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p, = inst.args_copy()
            if p == 0:
                continue
            if not 0 < p < 1:
                raise ValueError("candidate decoder requires nondeterministic DEM priors")
            dets, obs = set(), set()
            for target in inst.targets_copy():
                if target.is_relative_detector_id():
                    dets.symmetric_difference_update({target.val})
                elif target.is_logical_observable_id():
                    obs.symmetric_difference_update({target.val})
            if dets or obs:
                col = len(priors)
                detectors.extend((row, col) for row in sorted(dets))
                observables.extend((row, col) for row in sorted(obs))
                priors.append(p)

        def incidence(entries, count):
            rows, columns = zip(*entries) if entries else ([], [])
            return sparse.csr_matrix((np.ones(len(entries), dtype=np.uint8), (rows, columns)),
                                     shape=(count, len(priors)))

        probabilities = np.asarray(priors)
        return cls(incidence(detectors, dem.num_detectors),
                   incidence(observables, dem.num_observables),
                   probabilities, np.log1p(-probabilities) - np.log(probabilities))


@dataclass(frozen=True)
class Solve:
    correction: np.ndarray | None
    converged: bool
    iterations: int | None = None


class Solver(Protocol):
    def __call__(self, syndrome: np.ndarray) -> Solve: ...


SolverFactory = Callable[[sparse.csr_matrix, np.ndarray], Solver]


def _unconstrained(priors):
    def solve(syndrome):
        return Solve((priors > 0.5).astype(np.uint8) if not syndrome.any() else None, True)

    return solve


def bplsd_factory(checks, priors):
    from ldpc import BpLsdDecoder

    if not checks.shape[0] or not checks.shape[1]:
        # No active constraints or no mechanisms. Unconstrained columns are
        # independent Bernoulli variables under the original cost.
        return _unconstrained(priors)
    decoder = BpLsdDecoder(checks, error_channel=priors.tolist(), **BPLSD_OPTIONS)

    def solve(syndrome):
        result = decoder.decode(syndrome)
        # The flag reports BP convergence. The LSD fallback can yield a valid
        # correction after BP did not converge. Every result is parity checked.
        return Solve(np.array(result, copy=True), bool(decoder.converge), int(decoder.iter))

    return solve



BPLSD_OPTIONS = dict(bp_method="minimum_sum", max_iter=30, lsd_method="LSD_0", lsd_order=0)
BPOSD_OPTIONS = dict(bp_method="minimum_sum", max_iter=25, osd_method="osd0", osd_order=0)


def bposd_factory(checks, priors):
    from ldpc import BpOsdDecoder

    if not checks.shape[0] or not checks.shape[1]:
        return _unconstrained(priors)
    decoder = BpOsdDecoder(checks, error_channel=priors.tolist(), **BPOSD_OPTIONS)

    def solve(syndrome):
        result = decoder.decode(syndrome)
        return Solve(np.array(result, copy=True), bool(decoder.converge), int(decoder.iter))

    return solve


RELAY_OPTIONS = dict(pre_iter=80, num_sets=25, set_max_iter=60, gamma0=0.1,
                     gamma_dist_interval=(-0.19, 0.26), stop_nconv=1, seed=0)


def relay_factory(checks, priors):
    from relay_bp import RelayDecoderF64

    if not checks.shape[0] or not checks.shape[1]:
        return _unconstrained(priors)
    decoder = RelayDecoderF64(checks, priors, **RELAY_OPTIONS)

    def solve(syndrome):
        result = decoder.decode_detailed(syndrome)
        return Solve(np.array(result.decoding, copy=True) if result.success else None,
                     bool(result.success), int(result.iterations))

    return solve

def parity(matrix, vector):
    return np.asarray(matrix @ vector, dtype=np.uint8) & 1


def binary(values, width):
    array = np.asarray(values)
    if array.shape != (width,) or np.any((array != 0) & (array != 1)):
        raise ValueError(f"expected {width} binary inputs in declared detector order")
    return array.astype(np.uint8)


@dataclass(frozen=True)
class Candidate:
    correction: np.ndarray
    logical: tuple[int, ...]
    cost: float


@dataclass(frozen=True)
class Gap:
    status: Status
    anchor: Candidate | None
    reselected: Candidate | None
    anchored: float
    reselecting: float
    hidden: np.ndarray | None
    root: Candidate | None
    calls: int
    converged: tuple[bool, ...]
    iterations: tuple[int | None, ...]
    forced_valid: tuple[bool, ...]


class ForcedGap:
    def __init__(self, model: MechanismModel, visible, factory: SolverFactory = bplsd_factory):
        self.model = model
        self.visible = np.asarray(visible, dtype=int)
        nd = model.checks.shape[0]
        if (self.visible.ndim != 1 or np.any((self.visible < 0) | (self.visible >= nd))
                or len(self.visible) != len(set(self.visible))):
            raise ValueError("visible IDs must be unique detector row indices")
        self.hidden = np.setdiff1d(np.arange(nd), self.visible)
        self.open_checks = model.checks[self.visible]
        self.root_solver = factory(self.open_checks, model.priors)
        self.base_solver = factory(model.checks, model.priors)
        self.forced_checks = tuple(
            sparse.vstack([model.checks, model.observables[[i]]], format="csr")
            for i in range(model.observables.shape[0])
        )
        self.forced_solvers = tuple(factory(checks, model.priors) for checks in self.forced_checks)

    def _candidate(self, solve, checks, syndrome):
        if solve.correction is None:
            return None
        correction = np.asarray(solve.correction)
        if (correction.shape != self.model.priors.shape or np.any((correction != 0) & (correction != 1))
                or not np.array_equal(parity(checks, correction), syndrome)):
            return None
        return Candidate(correction, tuple(map(int, parity(self.model.observables, correction))),
                         float(self.model.weights @ correction))

    def label_prediction(self, full):
        syndrome = binary(full, self.model.checks.shape[0])
        solved = self.base_solver(syndrome)
        return self._candidate(solved, self.model.checks, syndrome)

    def virtual(self, visible):
        visible = binary(visible, len(self.visible))
        solved = self.root_solver(visible)
        root = self._candidate(solved, self.open_checks, visible)
        if root is None:
            return Gap(Status.ROOT_FAILED, None, None, np.nan, np.nan, None, None, 1,
                       (solved.converged,), (solved.iterations,), ())
        full = parity(self.model.checks, root.correction)
        return self._sector(full, root=root, calls=[solved])

    def closed(self, full):
        syndrome = binary(full, self.model.checks.shape[0])
        return self._sector(syndrome, root=None, calls=[])

    def _sector(self, full, *, root, calls):
        # Reuse the verified open candidate as the anchor in its virtual
        # sector. Closed scoring needs its own full-syndrome anchor.
        anchor = root
        hidden = full[self.hidden] if root is not None else None
        if anchor is None:
            solved = self.base_solver(full)
            calls.append(solved)
            anchor = self._candidate(solved, self.model.checks, full)
        valid = []
        pool = {}
        if anchor is not None:
            pool[anchor.logical] = anchor
            for i, (solver, checks) in enumerate(zip(self.forced_solvers, self.forced_checks)):
                syndrome = np.r_[full, 1 ^ anchor.logical[i]].astype(np.uint8)
                solved = solver(syndrome)
                calls.append(solved)
                candidate = self._candidate(solved, checks, syndrome)
                valid.append(candidate is not None)
                if candidate is not None:
                    previous = pool.get(candidate.logical)
                    if previous is None or candidate.cost < previous.cost:
                        pool[candidate.logical] = candidate
        ranked = sorted(pool.values(), key=lambda candidate: (candidate.cost, candidate.logical))
        if len(ranked) > 1:
            anchored = min(x.cost for x in ranked if x.logical != anchor.logical) - anchor.cost
            reselecting = ranked[1].cost - ranked[0].cost
            status = Status.OK if all(valid) else Status.PARTIAL
        else:
            anchored = reselecting = np.nan
            status = Status.BASE_FAILED if anchor is None else Status.NO_COMPETITOR
        return Gap(status, anchor, ranked[0] if ranked else None, anchored, reselecting, hidden, root,
                   len(calls), tuple(x.converged for x in calls), tuple(x.iterations for x in calls), tuple(valid))
