import numpy as np
import pytest

from valis import warp_tools

weightedstats = pytest.importorskip("weightedstats")


def _cases():
    rng = np.random.default_rng(0)
    for i in range(2000):
        n = int(rng.integers(1, 40))
        kind = i % 5
        if kind == 0:
            data = rng.normal(size=n)
            weights = rng.random(n)
        elif kind == 1:
            # Ties in data and weights, and zero weights
            data = rng.integers(0, 5, n).astype(float)
            weights = rng.integers(0, 4, n).astype(float)
        elif kind == 2:
            # Equal weights with an even count hit the "mean of two values" case
            data = rng.normal(size=2 * n)
            weights = np.ones(2 * n)
        elif kind == 3:
            # One dominant weight
            data = rng.normal(size=n)
            weights = rng.random(n)
            weights[rng.integers(n)] = weights.sum() + 1
        else:
            # Distances and similarities as in measure_error
            data = np.abs(rng.normal(0, 20, n))
            weights = rng.random(n).astype(np.float32).astype(float)
        yield data, weights


def test_weighted_median_matches_weightedstats():
    for data, weights in _cases():
        expected = weightedstats.weighted_median(data.tolist(), weights.tolist())
        got = warp_tools.weighted_median(data, weights)
        assert got == expected, (data, weights, got, expected)


def test_weighted_median_no_positive_weights():
    assert warp_tools.weighted_median([1.0, 2.0], [0.0, 0.0]) is None
    assert weightedstats.weighted_median([1.0, 2.0], [0.0, 0.0]) is None
