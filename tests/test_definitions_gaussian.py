"""The Gaussian filter against SciPy's."""

from __future__ import annotations

import numpy as np
import pytest

from morpha import GlobalException
from morpha.algorithms.linear import GaussianFilter

ndimage = pytest.importorskip("scipy.ndimage")
RNG = np.random.default_rng(9)


@pytest.mark.parametrize("sigma", [0.0, 0.1, 0.8, 2.5, 7.0])
@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (9, 7)])
def test_matches_scipy(shape, sigma):
    values = RNG.random(shape)

    got = GaussianFilter.invoke(values, sigma)

    want = ndimage.gaussian_filter(values, sigma, mode="mirror") if sigma else values
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_colour_images_are_filtered_by_channel():
    pixels = RNG.integers(0, 256, (6, 5, 3)).astype(np.uint8)

    got = GaussianFilter.invoke(pixels, 1.5)

    want = ndimage.gaussian_filter(pixels / 255, (1.5, 1.5, 0), mode="mirror")
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("sigma", [-0.5, 1001.0, np.inf])
def test_sigma_out_of_range(sigma):
    with pytest.raises(GlobalException, match="sigma must be from 0 to 1000"):
        GaussianFilter.invoke(np.zeros((3, 3)), sigma)
