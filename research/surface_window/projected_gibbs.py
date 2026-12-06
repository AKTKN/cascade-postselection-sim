"""Stationary local heat baths on projected raw-DEM mechanism flags."""

from collections import defaultdict
import numpy as np
from numba import njit


def local_cycles(defs, zset, seed):
    rng = np.random.default_rng(seed)
    keys = [sum(1 << int(t) for t in v) for v, p, target in defs]
    lookup = {sig: j for j, sig in enumerate(keys)}
    near = defaultdict(list)
    for j, (v, p, ts) in enumerate(defs):
        for t in v:
            near[t].append(j)
    moves = set()
    pairs = defaultdict(list)
    for i, (v, p, ts) in enumerate(defs):
        for j in sorted({j for t in v for j in near[t] if j > i}):
            key = keys[i] ^ keys[j]
            if key in lookup:
                moves.add(tuple(sorted((i, j, lookup[key]))))
            alternatives = pairs[key]
            # A bounded family of representatives is sufficient for stationarity.
            if len(alternatives) < 2:
                alternatives.append((i, j))
            else:
                a, b = alternatives[(i + j) % 2]
                if len({i, j, a, b}) == 4:
                    moves.add(tuple(sorted((i, j, a, b))))
        x = sum(1 << int(t) for t in v if t not in zset)
        z = keys[i] ^ x
        if x in lookup and z in lookup:
            moves.add(tuple(sorted((i, lookup[x], lookup[z]))))
    # Keep a uniform subset of microscopic moves, retaining all X/Z triple moves.
    moves = sorted(moves)
    if len(moves) > 32000:
        triple = [g for g in moves if len(g) == 3]
        quad = [g for g in moves if len(g) == 4]
        rng.shuffle(triple)
        rng.shuffle(quad)
        moves = triple[:16000] + quad[:16000]
    rng.shuffle(moves)
    ids = np.full((len(moves), 4), len(defs), np.int32)
    acceptance = np.zeros((len(moves), 16))
    odds = np.log([p / (1 - p) for v, p, ts in defs])
    for k, m in enumerate(moves):
        v = np.array(m)
        assert np.bitwise_xor.reduce(np.array([keys[i] for i in m], dtype=object)) == 0
        ids[k, : len(m)] = v
        for state in range(1, 2 ** len(m) - 1):
            bits = (state >> np.arange(len(m))) & 1
            delta = np.sum((1 - 2 * bits) * odds[v])
            acceptance[k, state] = 1 / (1 + np.exp(-delta))
    return ids, acceptance


@njit(cache=True)
def sweep(states, ids, acceptance, seed):
    np.random.seed(seed)
    for i in range(len(states)):
        x = states[i]
        for step in range(len(ids)):
            a, b, c, d = ids[step]
            pat = int(x[a]) + 2 * int(x[b]) + 4 * int(x[c]) + 8 * int(x[d])
            if pat and np.random.random() < acceptance[step, pat]:
                x[a] = not x[a]
                x[b] = not x[b]
                x[c] = not x[c]
                if d < len(x) - 1:
                    x[d] = not x[d]
