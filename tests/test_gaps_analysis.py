from itertools import product

import numpy as np
import pytest
import stim

from cascade_postselection.analysis import paper_per_qubit_round, postselection, risk
from cascade_postselection.gaps import ConstrainedGap, graphlike_mechanisms, project_mechanisms


def _enumerate(columns, n):
    best = {}
    for selected in product((0, 1), repeat=len(columns)):
        syndrome = np.zeros(n, dtype=np.uint8)
        logical, weight = 0, 0.0
        for flag, column in zip(selected, columns):
            if flag:
                syndrome[list(column.detectors)] ^= 1
                logical ^= column.logical
                weight += np.log((1 - column.probability) / column.probability)
        key = tuple(syndrome), logical
        best[key] = min(weight, best.get(key, np.inf))
    return best


def test_constrained_gaps_match_independent_enumeration():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.02) D0
        error(0.15) D0 D1 L0
        error(0.17) D1
        error(0.4) D1 L0
        error(0.25) L0
        error(0.05) D0 ^ D1
    """)
    columns = graphlike_mechanisms(dem)
    assert next(x.probability for x in columns if x.detectors == (0,)) == pytest.approx(0.1544)
    for visible in ((0, 1), (0,), ()):
        projected = project_mechanisms(columns, visible)
        assert any(not x.detectors and x.logical and x.probability == 0.25 for x in projected)
        if visible == (0,):
            assert any(not x.detectors and x.logical and x.probability == 0.4 for x in projected)
        expected = _enumerate(projected, len(visible))
        gap = ConstrainedGap(projected, len(visible))
        assert gap.both_classes
        syndromes = list(product((0, 1), repeat=len(visible)))
        for s in syndromes:
            np.testing.assert_allclose(gap.class_weights(s), [expected[s, logical] for logical in (0, 1)])
        actual = gap.signed_batch(np.asarray(syndromes, dtype=np.uint8))
        np.testing.assert_allclose(actual, [expected[s, 1] - expected[s, 0] for s in syndromes])


def test_unsupported_class_and_bit_only_logical_mechanism():
    columns = graphlike_mechanisms(stim.DetectorErrorModel("error(0.1) D0 L0"))
    closed = ConstrainedGap(columns, 1)
    assert not closed.both_classes
    np.testing.assert_array_equal(closed.class_weights([0]), [0, np.inf])
    opened = ConstrainedGap(project_mechanisms(columns, ()), 0)
    assert opened.both_classes
    assert opened.class_weights([])[1] == pytest.approx(np.log(9))


def test_threshold_acceptance_counts_ties_and_zero_error_bound():
    scores = np.array([0, 1, 1, 2], dtype=np.float32)
    failures = np.array([True, True, False, False])
    curves = postselection(scores, failures, [0.5, 0.25], [1, 2, 3], 0.95)
    tie, best = curves["by_acceptance"]
    assert tie["shots"] == 3 and tie["errors"] == 1
    assert tie["ler"] == 1 / 3 and tie["acceptance"] == 0.75
    assert best["errors"] == 0 and best["interval"][1] > 0
    assert curves["by_threshold"][-1]["ler"] is None
    assert risk(10, 10)["interval"][1] == 1
    assert paper_per_qubit_round(0.2, 3, 6) == pytest.approx((1 - (2 * 0.8**(1/3) - 1)**(1/6)) / 2)
