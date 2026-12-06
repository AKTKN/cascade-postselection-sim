"""Independent checks for visible conditional features and the diagnostic lower bound."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import stim


def toy_point():
    dem = stim.DetectorErrorModel("""
        error(.12) D0
        error(.05) D0 D1
        error(.15) D1 D2
        error(.08) D2 D3
        error(.10) D3 L0
        error(.04) D0 D2
        error(.06) D1 L0
        error(.02) D3
    """)
    return SimpleNamespace(
        raw_dem=dem,
        circuit=SimpleNamespace(detector_error_model=lambda **kw: dem, num_detectors=4),
        visible=(0, 1),
        hidden=(2, 3),
    )


def add_script_path(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "research" / "surface_window")
    )


def test_coupled_minima_by_edge_enumeration(monkeypatch):
    add_script_path(monkeypatch)
    from coupled_sectors import CoupledSectors
    from window_cut import NativeGraph

    p = toy_point()
    g = NativeGraph(p.raw_dem)
    flags = np.array(list(product((0, 1), repeat=len(g.left))), np.uint8)
    det = np.column_stack(
        [flags[:, (g.left == i) | (g.right == i)].sum(1) % 2 for i in range(g.n)]
    )
    obs = flags[:, g.logical].sum(1) % 2
    energy = flags @ g.weight
    visible = np.array(list(product((0, 1), repeat=2)), np.uint8)
    actual = CoupledSectors(p, 3, 1).batch(visible)
    for j, v in enumerate(visible):
        mask = (det[:, :2] == v).all(1)
        root = energy[mask].min()
        costs = []
        for h in product((0, 1), repeat=2):
            group = mask & (det[:, 2:] == h).all(1)
            costs.append([energy[group & (obs == a)].min() for a in (0, 1)])
        for k, lam in enumerate((0.5, 0.61, 0.78)):
            a, b = actual[j, 4 * k : 4 * k + 2] + root
            valid = [
                pair for pair in costs if np.allclose(sorted(pair), [a, b], atol=2e-5)
            ]
            target = min(u * lam + w * (1 - lam) for u, w in costs)
            assert any(abs(u * lam + w * (1 - lam) - target) < 2e-5 for u, w in valid)


def test_alias_distribution_and_terminal_draws(monkeypatch):
    add_script_path(monkeypatch)
    from hidden_mixture import HiddenMixture, parity_probability
    from hidden_genie import setup

    p = toy_point()
    probs = [0.12, 0.04]
    proj, silent, tables, defs = setup(p)
    v, group_p, _ = next(r for r in defs if r[0] == (0,))
    assert np.isclose(group_p, 0.12 * (1 - 0.04) + 0.04 * (1 - 0.12))
    for parity in (0, 1):
        prob, packed, o = tables[0][parity]
        take = ((packed[:, 0] >> 2) & 1).astype(bool)
        expected = (0.04 * (1 - 0.12) if parity else 0.04 * 0.12) / (
            group_p if parity else 1 - group_p
        )
        assert np.isclose(prob[take].sum(), expected)
    np.testing.assert_allclose(parity_probability(probs), group_p)
    model = HiddenMixture(p, 3, 1, 3)
    v = np.array(list(product((0, 1), repeat=2)), np.uint8)
    x = model.batch(v)
    np.testing.assert_array_equal(x[::-1], model.batch(v[::-1]))
    np.testing.assert_array_equal(
        x, np.concatenate([model.batch(row[None, :]) for row in v])
    )
    assert x.shape == (4, 24) and np.isfinite(x).all()


def test_local_heat_bath_detailed_balance(monkeypatch):
    add_script_path(monkeypatch)
    from projected_gibbs import local_cycles

    defs = [
        ((0,), 0.03, ()),
        ((1,), 0.04, ()),
        ((0, 1), 0.012, ()),
        ((0, 2), 0.07, ()),
        ((2,), 0.02, ()),
    ]
    ids, acc = local_cycles(defs, {0, 2}, 123)
    assert len(ids) > 1
    for indices, acceptance in zip(ids, acc):
        ps = np.array([defs[i][1] for i in indices if i < len(defs)])
        for state in range(2 ** len(ps)):
            b = (state >> np.arange(len(ps))) & 1
            prob = np.prod(np.where(b, ps, 1 - ps))
            other = np.prod(np.where(b, 1 - ps, ps))
            np.testing.assert_allclose(
                prob * acceptance[state], other * acceptance[(1 << len(ps)) - 1 - state]
            )


def test_orbit_weights_and_preserved_visible_syndrome(monkeypatch):
    """Average the actual correlated proposal over every state of a six-fault channel."""
    add_script_path(monkeypatch)
    from correlated_orbit import CorrelatedOrbit

    # Pure Z signatures {0}, {1}, {0,1}, pure X {2}, and mixed {0,2}, {1,2}.
    incidence = np.array(
        [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]]
    )
    states = np.array(list(product((0, 1), repeat=6)), dtype=bool)
    p = np.array([0.11, 0.19, 0.12, 0.18, 0.09, 0.14])
    physical = np.prod(np.where(states, p, 1 - p), axis=1)
    odds = np.log(p / (1 - p))
    masks = 1 << np.arange(6)
    expected = np.bincount(states @ masks, weights=physical, minlength=64)
    model = CorrelatedOrbit.__new__(CorrelatedOrbit)
    model.zpure = np.arange(3)
    model.buddies = [[(3, 4)], [(3, 5)], []]
    model.probs, model.logodds, model.delta = p, odds, np.eye(6, dtype=np.uint8)
    model.path = SimpleNamespace(paths=np.full((64, 1, 1), 7, dtype=np.uint8))
    rng = np.random.default_rng(885623)
    obtained = np.zeros(64)

    class TagRng:
        """Stratify the latent choice of the mixed mechanism at an idle X group."""

        def __init__(self, tag):
            self.tag = tag

        def choice(self, *args, **kwargs):
            if self.tag is not None:
                result, self.tag = self.tag, None
                return result
            return rng.choice(*args, **kwargs)

        def random(self, size):
            return rng.random(size)

    draws = 8192
    for i, state in enumerate(states):
        tags = enumerate(p[4:] / p[4:].sum()) if not state[4:].any() else [(None, 1.0)]
        for tag, mass in tags:
            model.truth = states.copy()
            changes, weights = model.draw(i, draws, TagRng(tag), advance=True)
            assert not np.any((changes @ incidence) % 2)
            assert not np.any(((model.truth[i] ^ state) @ incidence) % 2)
            ids = (state ^ changes) @ masks
            obtained += np.bincount(
                ids, weights=weights * physical[i] * mass / draws, minlength=64
            )
    np.testing.assert_allclose(obtained, expected, atol=0.0023, rtol=0.05)


def test_published_original_risk_bounds():
    import csv
    import json
    from scipy.optimize import brentq
    from scipy.special import rel_entr
    from scipy.stats import beta

    doc = Path(__file__).resolve().parents[1] / "docs/research/rare_learning"
    record = json.loads((doc / "targeted_bound.json").read_text())
    with (doc / "targeted_outer.csv").open() as table:
        values = np.array(
            [float(r["mean_weighted_failure"]) for r in csv.DictReader(table)]
        )
    n = len(values)
    assert n == 1024 and np.all(values >= 0)
    t, alpha = record["clip"], record["alpha"]
    mean = np.minimum(values / t, 1).mean()

    def divergence(candidate):
        return sum(rel_entr([mean, 1 - mean], [candidate, 1 - candidate]))

    mu = brentq(lambda m: n * divergence(m) - np.log(1 / 0.025), 1e-15, mean)
    lower = (mu - (1 - alpha)) * t / alpha
    closed = record["closed"]
    k, total = closed["accepted_failures"], closed["shots"]
    upper = beta.ppf(1 - 0.0125, k + 1, total - k) / alpha
    np.testing.assert_allclose(
        [lower, upper],
        [record["visible_lower"], closed["upper"]],
        atol=1e-14,
        rtol=1e-7,
    )
    assert closed["coverage_lower"] >= alpha and lower > 1.1 * upper
