"""Integrate correlated X/Z projected mechanisms along a Z-syndrome-preserving orbit."""

from collections import defaultdict
import numpy as np
from scipy.special import softmax, expit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from hidden_mixture import parity_probability
from window_cut import NativeGraph
from mixture_cycles import CycleProposal


class CorrelatedOrbit:
    def __init__(self, point, defs, errors, n_alias):
        graph = NativeGraph(point.circuit.detector_error_model(decompose_errors=True))
        pair = graph.right >= 0
        _, cc = connected_components(
            coo_matrix(
                (np.ones(pair.sum()), (graph.left[pair], graph.right[pair])),
                shape=(graph.n, graph.n),
            ),
            directed=False,
        )
        zset = set(np.flatnonzero(cc == cc[graph.left[graph.logical][0]])) & set(
            point.visible
        )
        self.zset = zset
        by_z = defaultdict(list)
        mixed = defaultdict(list)
        x_pure = {}
        z_pure = {}
        self.probs = np.array([r[1] for r in defs])
        width = (graph.n + 7) // 8
        self.delta = np.zeros((len(defs), width + 1 + (n_alias + 7) // 8), np.uint8)
        for j, (v, prob, targets) in enumerate(defs):
            z = tuple(a for a in v if a in zset)
            x = tuple(a for a in v if a not in zset)
            if z:
                by_z[z].append(j)
            if not x:
                z_pure[z] = j
            elif not z:
                x_pure[x] = j
            else:
                mixed[x].append((z, j))
            for t in targets:
                if t.is_logical_observable_id():
                    self.delta[j, width] ^= 1
                elif t.val in point.hidden:
                    self.delta[j, t.val // 8] ^= 1 << (t.val % 8)
                elif t.val >= graph.n:
                    b = t.val - graph.n
                    self.delta[j, width + 1 + b // 8] ^= 1 << (b % 8)
        self.truth = errors
        zids = {s: i for i, s in enumerate(by_z)}
        self.zpure = np.array([z_pure[s] for s in by_z])
        self.buddies = [[] for _ in by_z]
        for xs, ls in mixed.items():
            if xs in x_pure:
                for zs, j in ls:
                    self.buddies[zids[zs]].append((x_pure[xs], j))
        macro = np.column_stack(
            [np.bitwise_xor.reduce(errors[:, ids], axis=1) for ids in by_z.values()]
        )
        zdefs = [
            (s, parity_probability(self.probs[ids]), []) for s, ids in by_z.items()
        ]
        self.path = CycleProposal(point, zdefs, macro, 0)
        self.logodds = np.log(self.probs / (1 - self.probs))

    def draw(self, i, k, rng, advance=False):
        cycles = np.unpackbits(
            self.path.paths[i], axis=1, count=len(self.zpure), bitorder="little"
        )
        support = np.flatnonzero(cycles.any(0))
        orb = np.zeros((1, len(support)), np.uint8)
        for c in cycles[:, support]:
            orb = np.concatenate([orb, orb ^ c])
        factors = []
        candidates = defaultdict(list)
        state = self.truth[i]
        for col, e in enumerate(support):
            z = self.zpure[e]
            factors.append([(self.probs[z], int(state[z]), self.delta[z], (z,))])
            for x, m in self.buddies[e]:
                candidates[x].append((col, m))
        for x, ls in candidates.items():
            ids = [j for col, j in ls]
            active = np.flatnonzero(state[ids])
            if len(active) > 1:
                continue  # reveal this whole group
            q = self.probs[ids]
            q = q / q.sum()
            a = int(active[0]) if len(active) else rng.choice(len(ls), p=q)
            col, m = ls[a]
            r = int(state[x]) ^ int(state[m])
            cond = expit(self.logodds[m] + (1 - 2 * r) * self.logodds[x] - np.log(q[a]))
            factors[col].append(
                (cond, int(state[m]), self.delta[m] ^ self.delta[x], (m, x))
            )
        pf = [np.array([p for p, v, ds, ids in fs]) for fs in factors]
        base = np.array(
            [sum(v for p, v, ds, ids in fs) % 2 for fs in factors], np.uint8
        )
        parity = np.array([0.5 * (1 - np.prod(1 - 2 * ps)) for ps in pf])
        energy = orb @ ((1.0 - 2.0 * base) * np.log((1 - parity) / parity))
        prob = softmax(-energy)
        proposal = 0.25 * prob + 0.75 * softmax(-0.24 * energy)
        chosen = rng.choice(len(orb), size=k, p=proposal)
        weights = prob[chosen] / proposal[chosen]
        if advance:
            chosen = np.r_[chosen, rng.choice(len(prob), p=prob)]
        need = orb[chosen] ^ base
        out = np.zeros((len(chosen), self.delta.shape[1]), np.uint8)
        for col, (fs, ps) in enumerate(zip(factors, pf)):
            remaining = need[:, col].copy()
            suffix = np.cumprod((1 - 2 * ps)[::-1])[::-1]
            for j, (p, old, delta, ids) in enumerate(fs):
                if j == len(fs) - 1:
                    bit = remaining
                else:
                    # Conditional P(bit=1 | required parity of this suffix).
                    sign = 1.0 - 2.0 * remaining
                    cond = p * (1 - sign * suffix[j + 1]) / (1 + sign * suffix[j])
                    bit = rng.random(len(chosen)) < cond
                    remaining ^= bit.astype(np.uint8)
                if delta.any():
                    out[bit != old] ^= delta
                if advance and bit[-1] != old:
                    for pos in ids:
                        self.truth[i, pos] ^= True
        return out[:k], weights
