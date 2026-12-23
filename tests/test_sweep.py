"""Arguments and inputs at the edges of what operators accept."""

import numpy as np
import pytest

from morpha import BooleanImage, GlobalException, IntegerImage, from_numpy
from morpha.algorithms.hierarchy import MaxTree
from morpha.algorithms.mm.gray import GDilation, GErosion, GMedianMinimum
from morpha.algorithms.segmentation import OSR, SuperposeBorders
from morpha.algorithms.statistical import PCA
from morpha.algorithms.texture import CircularGranulometry, MultiResolutionHistogram
from morpha.algorithms.texture._discs import _steps, discClosing, discOpening
from morpha.util.se import FlatSE, NonFlatSE


def labels(shape) -> IntegerImage:
    image = IntegerImage(shape[1], shape[0], 1)
    image.setIntArray(np.arange(shape[0] * shape[1]) // 3)
    return image


def test_pca_invoke_all_takes_arrays():
    pixels = np.random.default_rng(0).integers(0, 256, (5, 4, 3)).astype(np.uint8)
    output, vectors, values, mean = PCA.invokeAll(pixels)
    assert isinstance(output, np.ndarray) and output.shape == pixels.shape
    assert np.array_equal(output, PCA.invoke(pixels))
    assert len(vectors) == len(values) == len(mean) == 3


def test_multi_resolution_histogram_of_a_boolean_image():
    mask = np.zeros((9, 9), bool)
    mask[2:7, 2:7] = True
    boolean = BooleanImage(9, 9, 1)
    boolean.setBooleanArray(mask.reshape(-1))
    assert MultiResolutionHistogram.invoke(boolean) == MultiResolutionHistogram.invoke(
        mask.astype(np.uint8) * 255
    )


def test_median_minimum_without_neighbours_keeps_the_image():
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    empty = FlatSE.square(3)
    empty.fill(False)
    assert np.array_equal(GMedianMinimum.invoke(pixels, empty), pixels)


@pytest.mark.parametrize("radius", [-1, 0])
def test_gaussian_element_radius_is_at_least_one(radius):
    assert np.array_equal(
        NonFlatSE.Gaussian(radius).getDoubleArray(), NonFlatSE.Gaussian(1).getDoubleArray()
    )


@pytest.mark.parametrize("node", [-1, 10**6])
def test_members_of_a_node_that_is_not_there(node):
    tree = MaxTree.invoke(np.arange(6, dtype=np.uint8).reshape(2, 3))
    with pytest.raises(GlobalException, match="node must be from 0 to"):
        tree.members(node)


def test_over_segmentation_needs_maps_of_one_size():
    with pytest.raises(GlobalException, match="same dimensions"):
        OSR.invoke(labels((4, 4)), labels((6, 6)))


@pytest.mark.parametrize("color", [[256], [-1]])
def test_border_colour_outside_the_byte_range(color):
    base = np.zeros((3, 3), np.uint8)
    with pytest.raises(GlobalException, match="from 0 to 255"):
        SuperposeBorders.invoke(labels((3, 3)), base, color)


@pytest.mark.parametrize("seed", range(3))
def test_capped_discs_give_the_uncapped_result(seed):
    image = from_numpy(np.random.default_rng(seed).random((2, 7)))
    radius = 2 * (7 + 2) + 5
    for disc, first, second in (
        (discOpening, GErosion, GDilation),
        (discClosing, GDilation, GErosion),
    ):
        expected = image
        for se in _steps(radius):
            expected = first.invoke(expected, se)
        for se in reversed(_steps(radius)):
            expected = second.invoke(expected, se)
        assert np.array_equal(disc(image, radius).getDoubleArray(), expected.getDoubleArray())


def test_granulometry_with_a_huge_step():
    pixels = np.random.default_rng(1).integers(1, 256, (6, 7)).astype(np.uint8)
    huge = CircularGranulometry.invoke(pixels, 2, 2**31, 0)
    assert huge == CircularGranulometry.invoke(pixels, 2, 100, 0)
