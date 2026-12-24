"""Structuring elements and the filters built on them, compared with SciPy and scikit-image."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference

from morpha.algorithms.linear import Convolution, MeanFilter
from morpha.algorithms.mm.gray.nonflat import GNFDilation, GNFErosion
from morpha.util.se import NonFlatSE
from morpha.util.se.FlatSE import FlatSE

ndi = reference("scipy.ndimage")
morphology = reference("skimage.morphology")

# Far outside [0, 1], where a weight that merely stands for "outside" would win.
IMAGE = np.random.default_rng(11).normal(0.0, 8.0, (13, 17))

WEIGHTED = [NonFlatSE.cylinder, NonFlatSE.cone]


def parts(se):
    weights = se.to_numpy()
    inside = ~np.isnan(weights)
    return inside, np.where(inside, weights, 0.0)


@pytest.mark.parametrize("radius", [1, 2, 4])
def test_flat_elements(radius):
    size = 2 * radius + 1
    np.testing.assert_array_equal(FlatSE.disk(radius).to_numpy(), morphology.disk(radius) > 0)
    np.testing.assert_array_equal(FlatSE.square(size).to_numpy(), np.ones((size, size)) > 0)
    cross = np.zeros((size, size), bool)
    cross[radius] = cross[:, radius] = True
    np.testing.assert_array_equal(FlatSE.cross(size).to_numpy(), cross)


@pytest.mark.parametrize("make", WEIGHTED)
@pytest.mark.parametrize("radius", [1, 2, 4])
@pytest.mark.parametrize("height", [0.5, -0.5])
def test_weighted_morphology(make, radius, height):
    se = make(radius, height)
    inside, weights = parts(se)

    np.testing.assert_allclose(
        GNFDilation.invoke(IMAGE, se),
        ndi.grey_dilation(
            IMAGE, footprint=inside, structure=weights, mode="constant", cval=-np.inf
        ),
    )
    np.testing.assert_allclose(
        GNFErosion.invoke(IMAGE, se),
        ndi.grey_erosion(IMAGE, footprint=inside, structure=weights, mode="constant", cval=np.inf),
    )


@pytest.mark.parametrize("make", WEIGHTED)
def test_convolution_with_a_weighted_element(make):
    se = make(2, 0.5)
    _, weights = parts(se)

    expected = ndi.convolve(IMAGE, weights, mode="mirror") / weights.sum()

    np.testing.assert_allclose(Convolution.invoke(IMAGE, se), expected)


@pytest.mark.parametrize("radius", [1, 3, 6])
def test_gaussian_element(radius):
    impulse = np.zeros((2 * radius + 1,) * 2)
    impulse[radius, radius] = 1.0

    expected = ndi.gaussian_filter(impulse, radius / 3, radius=radius, mode="constant")

    np.testing.assert_allclose(NonFlatSE.Gaussian(radius).to_numpy(), expected)


@pytest.mark.parametrize("size, side", [(3, 3), (4, 5), (5, 5), (8, 9)])
def test_mean_filter(size, side):
    if size != side:
        with pytest.warns(UserWarning, match="odd size"):
            got = MeanFilter.invoke(IMAGE, size)
    else:
        got = MeanFilter.invoke(IMAGE, size)

    np.testing.assert_allclose(got, ndi.uniform_filter(IMAGE, side, mode="mirror"))
