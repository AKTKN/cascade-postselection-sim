"""Check the physical data identities, syndrome-preserving kernels, and odd/even alias tables."""

import json
import numpy as np
from scipy.sparse import coo_matrix

from correlated_orbit import CorrelatedOrbit
from data import load_prepared, point_dir
from hidden_genie import setup
from hidden_mixture import WORK
from projected_gibbs import local_cycles, sweep
from targeted_bound import OUTER_SEEDS


def run():
    point = load_prepared(point_dir(11, 4) / "point")
    proj, silent, tables, defs = setup(point)
    n = point.circuit.num_detectors
    row = []
    col = []
    bits = []
    for j, (v, p, targets) in enumerate(defs):
        for target in targets:
            row.append(
                n + len(tables) if target.is_logical_observable_id() else target.val
            )
            col.append(j)
            bits.append(1)
    matrix = coo_matrix(
        (np.array(bits, np.uint8), (row, col)), shape=(n + len(tables) + 1, len(defs))
    ).tocsr()
    rows = []
    for seed in OUTER_SEEDS:
        det, obs, flags = proj.compile_sampler(seed=seed).sample(
            256, return_errors=True
        )
        original = flags.copy()
        exact = (matrix @ flags.T).T & 1
        np.testing.assert_array_equal(exact[:, :-1], det)
        np.testing.assert_array_equal(exact[:, -1:], obs)
        oracle = CorrelatedOrbit(point, defs, flags, len(tables))
        for path in oracle.path.paths:
            cycles = np.unpackbits(
                path, axis=1, count=oracle.path.mat.shape[1], bitorder="little"
            )
            assert not ((oracle.path.mat @ cycles.T) & 1).any()
        rng = np.random.default_rng(seed + 60201)
        moves, acc = local_cycles(defs, oracle.zset, seed + 1)
        states = np.pad(flags, ((0, 0), (0, 1)), constant_values=False)
        sweep(states, moves, acc, seed + 60199)
        flags[:] = states[:, :-1]
        for i in range(len(flags)):
            oracle.draw(i, 8, rng, advance=True)
        after = (matrix @ flags.T).T & 1
        np.testing.assert_array_equal(exact[:, point.visible], after[:, point.visible])
        delta = np.zeros((len(flags), oracle.delta.shape[1]), np.uint8)
        for j, row in enumerate(flags ^ original):
            if row.any():
                delta[j] = np.bitwise_xor.reduce(oracle.delta[row], axis=0)
        drift = exact ^ after
        packed = np.column_stack(
            [
                np.packbits(drift[:, :n], axis=1, bitorder="little"),
                drift[:, -1],
                np.packbits(drift[:, n:-1], axis=1, bitorder="little"),
            ]
        )
        np.testing.assert_array_equal(packed, delta)
        rows.append(
            dict(
                seed=seed,
                outer=len(flags),
                paths=8 * len(flags),
                local_moves=len(moves),
                moved=int(np.any(flags != original, axis=1).sum()),
            )
        )
    for even, odd in tables:
        assert not even[1][0].any() and even[2][0] == 0
        for prob, hm, om in (even, odd):
            np.testing.assert_allclose(sum(prob), 1, atol=1e-12)
    assert all(set(ds).isdisjoint(point.visible) for ds, o, p in silent)
    result = dict(
        projected_groups=len(defs),
        alias_tables=len(tables),
        silent_terms=len(silent),
        checks=rows,
    )
    (WORK / "bound_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run()
