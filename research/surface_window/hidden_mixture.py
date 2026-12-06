"""Visible-only matching ensembles with sampled terminal detector completions."""

import argparse
import hashlib
import itertools
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import pymatching
import stim
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from data import POINTS, load_prepared, point_dir, save
from window_cut import NativeGraph

WORK = Path("runs/surface-hidden-mixture")


def parity_probability(prob):
    return -np.expm1(np.log1p(-2 * np.array(prob)).sum()) / 2


class HiddenMixture:
    def __init__(self, point, d, L, copies):
        self.copies = copies
        g = NativeGraph(point.circuit.detector_error_model(decompose_errors=True))
        pair = g.right >= 0
        adj = coo_matrix(
            (np.ones(pair.sum()), (g.left[pair], g.right[pair])), shape=(g.n, g.n)
        )
        _, component = connected_components(adj, directed=False)
        (label,) = set(component[g.left[g.logical]])
        z = np.flatnonzero(component == label)
        assert np.all(component[list(point.hidden)] == label)
        zset = set(z)
        zv = [n for n in point.visible if n in zset]
        self.zcols = [j for j, n in enumerate(point.visible) if n in zset]
        nv, nh = len(zv), len(point.hidden)
        self.nv, self.nh = nv, nh
        node = {v: k for k, v in enumerate([*zv, *point.hidden])}
        # Collapse equal visible CSS signatures. The complete raw DEM samples a
        # product of Bernoulli mechanisms; parity merging preserves that marginal.
        groups = defaultdict(lambda: defaultdict(list))
        for op in point.raw_dem.flattened():
            if op.type != "error":
                continue
            ds = sorted(
                node[t.val]
                for t in op.targets_copy()
                if t.is_relative_detector_id() and t.val in zset
            )
            assert len(ds) <= 2
            logical = int(any(t.is_logical_observable_id() for t in op.targets_copy()))
            v = tuple(j for j in ds if j < nv)
            h = tuple(j - nv for j in ds if j >= nv)
            if v or h or logical:
                groups[v][(h, logical)].append(op.args_copy()[0])
        silent = stim.DetectorErrorModel()

        def targets(h, o):
            return [stim.target_relative_detector_id(i) for i in h] + (
                [stim.target_logical_observable_id(0)] if o else []
            )

        for (h, o), probs in groups.pop(()).items():
            silent.append("error", parity_probability(probs), targets(h, o))
        for i in range(nh):
            silent.append("detector", [], [stim.target_relative_detector_id(i)])
        silent.append("logical_observable", [], [stim.target_logical_observable_id(0)])
        self.seed = 7587100 + d * 31 + L
        self.bank_h, self.bank_o, _ = silent.compile_sampler(seed=self.seed).sample(
            8192
        )
        self.bank_h = self.bank_h.astype(np.uint8)
        # Each flagged projected edge encodes either a deterministic logical toggle
        # or a small set of mutually ambiguous (hidden syndrome,observable) outcomes.
        self.alias = []
        self.open = [pymatching.Matching() for _ in range(4)]
        rng = np.random.default_rng(self.seed + 1)
        for v, alts in groups.items():
            prob = np.array([parity_probability(ps) for ps in alts.values()])
            w = np.log(1 / parity_probability(prob) - 1)
            flags = set()
            if len(alts) == 1 and not next(iter(alts))[0]:
                h, o = next(iter(alts))
                assert not h
                if o:
                    flags = {0}
            else:
                fid = len(self.alias) + 1
                flags = {fid}
                states = np.array(
                    list(itertools.product([0, 1], repeat=len(alts))), np.uint8
                )
                prob_state = np.prod(np.where(states, prob, 1 - prob), axis=1)
                outcomes = np.zeros((len(states), nh + 1), np.uint8)
                for j, (h, o) in enumerate(alts):
                    for k in h:
                        outcomes[:, k] ^= states[:, j]
                    if o:
                        outcomes[:, -1] ^= states[:, j]
                tables = []
                for parity in (0, 1):
                    mask = states.sum(1) % 2 == parity
                    cdf = np.cumsum(prob_state[mask])
                    cdf /= cdf[-1]
                    # Only store the varying columns.
                    tables.append((cdf, outcomes[mask]))
                self.alias.append(tables)
            for j, graph in enumerate(self.open):
                strength = (0, 0.25, 0.5, 0.85)[j]
                cost = w * (
                    np.exp(strength * rng.normal() - 0.5 * strength**2) if j else 1.0
                )
                if len(v) == 2:
                    graph.add_edge(*v, fault_ids=flags, weight=cost)
                else:
                    graph.add_boundary_edge(v[0], fault_ids=flags, weight=cost)
        for graph in self.open:
            graph.ensure_num_fault_ids(len(self.alias) + 1)
        self.closed = pymatching.Matching()
        for i, j, w, o in zip(g.left, g.right, g.weight, g.logical):
            if i not in zset:
                continue
            if j >= 0:
                self.closed.add_edge(node[i], node[j], weight=w)
            elif o:
                self.closed.add_edge(node[i], nv + nh, weight=w)
            else:
                self.closed.add_boundary_edge(node[i], weight=w)
        # Shared, reproducible draws indexed by a hash of the online input.
        self.random = (
            np.random.default_rng(self.seed + 2)
            .random((8192, len(self.alias)))
            .astype(np.float32)
        )
        self.compact = []
        for tables in self.alias:
            cols = np.flatnonzero(np.concatenate([s for c, s in tables]).any(0))
            self.compact.append((cols, [(c, s[:, cols]) for c, s in tables]))

    def batch(self, vis):
        z = vis[:, self.zcols].astype(np.uint8)
        keys = np.array(
            [
                int.from_bytes(
                    hashlib.blake2s(row.tobytes(), digest_size=4).digest(), "little"
                )
                for row in np.packbits(vis, axis=1, bitorder="little")
            ],
            np.int64,
        )
        flags = [graph.decode_batch(z) for graph in self.open]
        results = []
        for j in range(4):
            draws = (keys[:, None] + np.arange(self.copies) * 619 + j * 997) % len(
                self.bank_h
            )
            lookup = draws.ravel()
            size = len(lookup)
            h = np.empty((size, self.nh + 1), np.uint8)
            h[:, :-1] = self.bank_h[(lookup * 71 + 17) % len(self.bank_h)]
            h[:, -1] = self.bank_o[
                (lookup * 71 + 17) % len(self.bank_h), 0
            ] ^ np.repeat(flags[j][:, 0], self.copies)
            for k, (cols, tables) in enumerate(self.compact):
                f = np.repeat(flags[j][:, k + 1], self.copies).astype(bool)
                for state, (cdf, vals) in enumerate(tables):
                    take = np.flatnonzero(f == state)
                    inds = np.searchsorted(cdf, self.random[lookup[take], k])
                    h[np.ix_(take, cols)] ^= vals[inds]
            b = np.zeros((size * 2, self.nv + self.nh + 1), np.uint8)
            b[:, : self.nv] = np.repeat(z, self.copies * 2, axis=0)
            b[:, self.nv : -1] = np.repeat(h[:, :-1], 2, axis=0)
            b[1::2, -1] = 1
            cs = self.closed.decode_batch(b, return_weights=True)[1].reshape(-1, 2)
            signed = ((cs[:, 1] - cs[:, 0]) * (1.0 - 2.0 * h[:, -1])).reshape(
                len(z), self.copies
            )
            results.append(signed)
        merged = np.concatenate(results, axis=1)
        out = []
        for margin in [results[0], np.concatenate(results[:2], axis=1), merged]:
            g = abs(margin)
            for scale in (0.3, 0.6, 1.0):
                out.append(np.log(expit(-scale * g).mean(1) + 1e-20))
            out.extend(
                [
                    g.min(1),
                    g.mean(1),
                    g.std(1),
                    np.mean(margin < 0, axis=1),
                    margin.min(1),
                ]
            )
        return np.column_stack(out).astype(np.float32)


def run(i, splits, copies):
    d, L = POINTS[i]
    path = point_dir(d, L)
    point = load_prepared(path / "point")
    m = HiddenMixture(point, d, L, copies)
    for s in splits:
        dest = WORK / f"d{d}_L{L}_{s}_K{copies}.npz"
        if dest.exists():
            continue
        with np.load(path / f"{s}.npz") as f:
            packed = f["packed"]
        arr = []
        t = time.monotonic()
        for j in range(0, len(packed), 24):
            v = np.unpackbits(packed[j : j + 24], axis=1, bitorder="little")[
                :, point.visible
            ]
            arr.append(m.batch(v))
        save(dest, features=np.concatenate(arr))
        print(i, s, len(packed), round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("splits", nargs="+")
    p.add_argument("--copies", type=int, default=3)
    a = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    run(a.index, a.splits, a.copies)
