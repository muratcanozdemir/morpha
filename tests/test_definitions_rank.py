"""The gray rank filter against its definition, whatever the size of its bands."""

from __future__ import annotations

import numpy as np
import pytest

from morpha.algorithms.mm.gray import GRankFilter
from morpha.util.se.FlatSE import FlatSE

ndimage = pytest.importorskip("scipy.ndimage")
RNG = np.random.default_rng(11)


@pytest.mark.parametrize("samples", [1, 100, 1 << 20])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (8, 1), (13, 7)])
def test_ranks_of_each_window(monkeypatch, shape, samples):
    monkeypatch.setitem(GRankFilter.execute.__globals__, "_SAMPLES", samples)
    pixels = RNG.integers(0, 256, shape).astype(np.uint8)

    for rank in (0, 7, 24):
        got = GRankFilter.invoke(pixels, FlatSE.square(5), rank)

        want = ndimage.rank_filter(pixels, rank, size=5, mode="nearest")
        np.testing.assert_array_equal(got, want)
