"""Conditionally resample a finite space of syndrome-preserving logical paths."""

import numpy as np
import pymatching
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from window_cut import NativeGraph


class CycleProposal:
    def __init__(self, p, defs, errors, n_alias):
        native = NativeGraph(p.circuit.detector_error_model(decompose_errors=True))
        pair = native.right >= 0
        adj = coo_matrix(
            (np.ones(pair.sum()), (native.left[pair], native.right[pair])),
            shape=(native.n, native.n),
        )
        _, cc = connected_components(adj, directed=False)
        zset = set(np.flatnonzero(cc == cc[native.left[native.logical][0]])) & set(
            p.visible
        )
        vis = sorted(zset)
        local = {t: j for j, t in enumerate(vis)}
        pure = [j for j, (v, prob, ts) in enumerate(defs) if set(v) <= zset]
        self.truth = errors[:, pure]
        self.w = np.array([np.log(1 / defs[j][1] - 1) for j in pure])
        coords = p.circuit.get_detector_coordinates()
        width = (native.n + 7) // 8
        self.delta = np.zeros((len(pure), width + 1 + (n_alias + 7) // 8), np.uint8)
        rows = []
        cols = []
        for e, j in enumerate(pure):
            v, prob, targets = defs[j]
            for t in v:
                rows.append(local[t])
                cols.append(e)
            for t in targets:
                if t.is_logical_observable_id():
                    self.delta[e, width] ^= 1
                else:
                    k = t.val
                    if k in zset:
                        continue
                    if k < native.n:
                        self.delta[e, k // 8] ^= 1 << (k % 8)
                    else:
                        k -= native.n
                        self.delta[e, width + 1 + k // 8] ^= 1 << (k % 8)
        mat = coo_matrix(
            (np.ones(len(rows), np.uint8), (rows, cols)), shape=(len(vis), len(pure))
        ).tocsr()
        # The revealed side information includes the non-pure group parities.
        # This residual is invariant across the full subsequently enumerated orbit.
        syndrome = (mat @ self.truth.T.astype(np.uint8)).T & 1
        rng = np.random.default_rng(30188)
        ymax = max(coords[t][1] for t in vis)
        self.paths = []
        for fraction, noise in (
            (0.18, 0),
            (0.5, 0),
            (0.82, 0),
            (0.5, 0.22),
            (0.5, 0.38),
            (0.25, 0.30),
            (0.75, 0.30),
            (0.5, 0.55),
        ):
            graph = pymatching.Matching()
            for e, j in enumerate(pure):
                v = defs[j][0]
                kw = dict(
                    weight=self.w[e] * np.exp(noise * rng.normal() - 0.5 * noise**2),
                    fault_ids={e},
                )
                if len(v) == 2:
                    graph.add_edge(local[v[0]], local[v[1]], **kw)
                elif coords[v[0]][1] <= fraction * ymax:
                    graph.add_edge(local[v[0]], len(vis), **kw)
                else:
                    graph.add_boundary_edge(local[v[0]], **kw)
            z = np.repeat(
                np.column_stack([syndrome, np.zeros(len(syndrome), np.uint8)]),
                2,
                axis=0,
            )
            z[1::2, -1] = 1
            sol = graph.decode_batch(z, bit_packed_predictions=True)
            path = sol[::2] ^ sol[1::2]
            self.paths.append(path)
        self.paths = np.stack(self.paths, axis=1)
        self.mat = mat

    def draw(self, i, k, rng):
        cycles = np.unpackbits(
            self.paths[i], axis=1, count=len(self.w), bitorder="little"
        )
        support = np.flatnonzero(cycles.any(0))
        assert not ((self.mat[:, support] @ cycles[:, support].T) & 1).any()
        orbit = np.zeros((1, len(support)), np.uint8)
        for c in cycles[:, support]:
            orbit = np.concatenate([orbit, orbit ^ c])
        cost = orbit @ (self.w[support] * (1.0 - 2.0 * self.truth[i, support]))
        prob = softmax(-cost)
        proposal = 0.30 * prob + 0.70 * softmax(-0.24 * cost)
        chosen = rng.choice(len(orbit), size=k, p=proposal)
        deltas = np.zeros((len(orbit), self.delta.shape[1]), np.uint8)
        for j, e in enumerate(support):
            deltas[orbit[:, j] != 0] ^= self.delta[e]
        return deltas[chosen], prob[chosen] / proposal[chosen]
