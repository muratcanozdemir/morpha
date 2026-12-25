"""The median filter against SciPy's and NumPy's median."""

from __future__ import annotations

import numpy as np
import pytest

from morpha import from_numpy
from morpha.algorithms.mm.gray import GMedianFilter
from morpha.util.se.FlatSE import FlatSE

ndimage = pytest.importorskip("scipy.ndimage")
RNG = np.random.default_rng(5)


@pytest.mark.parametrize("size", [3, 5])
@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (9, 7)])
def test_median_of_each_window(shape, size):
    pixels = RNG.integers(0, 256, shape).astype(np.uint8)

    got = GMedianFilter.invoke(pixels, FlatSE.square(size))

    np.testing.assert_array_equal(got, ndimage.median_filter(pixels, size, mode="nearest"))


def test_colour_images_are_filtered_by_channel():
    pixels = RNG.integers(0, 256, (6, 5, 3)).astype(np.uint8)

    image = GMedianFilter.invoke(from_numpy(pixels), FlatSE.square(3))

    want = ndimage.median_filter(pixels, size=(3, 3, 1), mode="nearest")
    np.testing.assert_array_equal(image.to_numpy(), want)
