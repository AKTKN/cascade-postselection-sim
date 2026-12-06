"""Exact density and Stim fault-order checks for the strip proposal."""

from itertools import product

import numpy as np
from data import load_prepared, point_dir
from rare_training import COMPONENTS, StripProposal


def check(d=11, L=4):
    point = load_prepared(point_dir(d, L) / "point")
    proposal = StripProposal(point)
    lookup = proposal.lookup

    # Exhaustively reconstruct the target distribution of a toy product model.
    toy = object.__new__(StripProposal)
    toy.p = np.array([0.03, 0.09, 0.04, 0.02])
    toy.groups = np.array(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [1, 0, 0, 1],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ],
        dtype=bool,
    )
    toy.masks = np.packbits(toy.groups, axis=1, bitorder="little")
    toy.lookup = lookup
    toy.odds = proposal.odds
    bits = np.array(list(product((0, 1), repeat=len(toy.p))), dtype=np.uint8)
    target = np.prod(np.where(bits, toy.p, 1 - toy.p), axis=1)

    def probability(g, s):
        multiplier = np.where(g, s, 1)
        q = toy.p * multiplier / (1 + toy.p * (multiplier - 1))
        return np.prod(np.where(bits, q, 1 - q), axis=1)

    mixture = np.mean([probability(g, s) for g, s in zip(toy.groups, toy.odds)], axis=0)
    weights = toy.weights(np.packbits(bits, axis=1, bitorder="little"))
    np.testing.assert_allclose(weights * mixture, target, rtol=1e-13, atol=1e-17)
    assert weights.max() <= COMPONENTS

    # Check that the latent error IDs used for the weights match Stim's output.
    for c in [0, 1, 2, 5]:
        dem = proposal.component(c)
        det, obs, errors = dem.compile_sampler(seed=8301 + c).sample(
            64, return_errors=True
        )
        decoded_d = np.zeros_like(det)
        decoded_o = np.zeros_like(obs[:, 0])
        for j, targets in enumerate(proposal.targets):
            for t in targets:
                if t.is_relative_detector_id():
                    decoded_d[:, t.val] ^= errors[:, j]
                elif t.is_logical_observable_id():
                    decoded_o ^= errors[:, j]
        np.testing.assert_array_equal(decoded_d, det)
        np.testing.assert_array_equal(decoded_o, obs[:, 0])
    print("all 16 toy states and 256 raw-DEM records reproduced")


if __name__ == "__main__":
    check()
