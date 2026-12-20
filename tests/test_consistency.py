"""Regressions: label values, mixed image types, ranges and argument checks."""

import numpy as np
import pytest

from morpha import DoubleImage, GlobalException, IntegerImage, Point
from morpha.algorithms.arithmetic.AbsSubtraction import AbsSubtraction
from morpha.algorithms.arithmetic.Maximum import Maximum
from morpha.algorithms.arithmetic.Minimum import Minimum
from morpha.algorithms.conversion.DistanceFromHSYColor import DistanceFromHSYColor
from morpha.algorithms.conversion.RGB2HSY import RGB2HSY
from morpha.algorithms.flatzones.angular.AngularQFZ import AngularQFZ
from morpha.algorithms.flatzones.color.ColorQFZRGBMarginalFromMarkers import (
    ColorQFZRGBMarginalFromMarkers,
)
from morpha.algorithms.geometric.Crop import Crop
from morpha.algorithms.geometric.Flip import Flip
from morpha.algorithms.geometric.Resample import Resample
from morpha.algorithms.geometric.Rotation import Rotation
from morpha.algorithms.mm.gray.connected.attribute.MultiSdev2 import MultiSdev2
from morpha.algorithms.mm.multi.connected.MMaxTreeIncrAttrOpening import MMaxTreeIncrAttrOpening
from morpha.algorithms.mm.multi.connected.attribute.MultiArea import MultiArea
from morpha.algorithms.shape.ConnectedComponentFromSeed import ConnectedComponentFromSeed
from morpha.algorithms.statistical.PCA import PCA
from morpha.algorithms.statistical.ReversePCA import ReversePCA
from morpha.util.ordering.Lexico import Lexico

LABELS = [0, 1, 2, 5, 100, -1, -7, 123456789, 2**31 - 1, -(2**31)]


def integerImage(values):
    image = IntegerImage(len(values), 1, 1)
    image.setIntArray(np.array(values))
    return image


def doubleImage(values):
    image = DoubleImage(len(values), 1, 1)
    image.setDoubleArray(np.array(values))
    return image


def test_integer_levels_survive_the_double_view():
    image = integerImage(LABELS)
    copy = IntegerImage(len(LABELS), 1, 1)
    copy.setDoubleArray(image.getDoubleArray())
    assert copy.getIntArray().tolist() == LABELS
    for i in range(len(LABELS)):
        copy.setDouble(i, image.getDouble(i))
    assert copy.getIntArray().tolist() == LABELS


def test_geometry_keeps_labels():
    image = integerImage(LABELS)
    n = len(LABELS)
    assert Flip.invoke(image, Flip.horizontal).getIntArray().tolist() == LABELS[::-1]
    assert Crop.invoke(image, Point(0, 0), Point(n, 1)).getIntArray().tolist() == LABELS
    assert Rotation.invoke(image, 0.0, 0).getIntArray().tolist() == LABELS
    assert Resample.invoke(image, 1.0, 1.0, 0).getIntArray().tolist() == LABELS


def test_flip_keeps_double_precision():
    flipped = Flip.invoke(doubleImage([0.123456, 0.9]), Flip.horizontal)
    assert flipped.getDoubleArray().tolist() == [0.9, 0.123456]


@pytest.mark.parametrize("operator", [AbsSubtraction, Maximum, Minimum])
def test_mixed_inputs_give_a_double_image(operator):
    levels = integerImage([0, 0])
    assert isinstance(operator.invoke(levels, doubleImage([0.25, 0.75])), DoubleImage)


def test_hsy_distance_weighs_hue_for_saturated_pixels():
    hue, _, luma = RGB2HSY.convert(1.0, 0.0, 0.0)
    image = DoubleImage(1, 1, 3)
    image.setDoubleArray(np.array([hue, 1.0, luma + 0.4]))
    assert DistanceFromHSYColor.invoke(image, 1.0, 0.0, 0.0).getDoubleArray()[0] < 0.01


def test_multi_sdev2_is_a_standard_deviation():
    # Distances from the centre are 0.5, 0.5, 0 and 0: their deviation is 0.25.
    image = doubleImage([0.0, 1.0, 0.5, 0.5])
    pixels = [Point(x, 0) for x in range(4)]
    assert MultiSdev2(63.7).test(pixels, image)
    assert not MultiSdev2(63.8).test(pixels, image)


def test_angular_zones_accept_the_ends_of_the_range():
    image = doubleImage([0.1, 0.1, 0.6])
    assert len(set(AngularQFZ.invoke(image, 0.0, 1.0).getIntArray())) == 2


def test_marker_mask_size_is_checked():
    image = np.zeros((2, 3, 3), np.uint8)
    with pytest.raises(GlobalException):
        ColorQFZRGBMarginalFromMarkers.invoke(image, 0, 0, np.ones((3, 3), bool))


def test_seed_outside_the_image_raises():
    with pytest.raises(GlobalException):
        ConnectedComponentFromSeed.invoke(np.ones((2, 2), bool), Point(2, 0))


def test_pca_of_one_channel_reverses():
    image = doubleImage([0.1, 0.4, 0.7])
    output, vectors, values, mean = PCA.invokeAll(image)
    assert values == pytest.approx([0.09])
    restored = ReversePCA.invoke(output, vectors, mean)
    assert restored.getDoubleArray().tolist() == image.getDoubleArray().tolist()


def test_zero_is_false_in_an_integer_image():
    image = IntegerImage(2, 1, 1)
    image.setDoubleArray(np.array([0.0, 1.0]))
    assert image.getBooleanArray().tolist() == [False, True]
    assert image.getDoubleArray()[0] == image.getDouble(0) == 0.0
    image.fillDouble(0.0)
    assert not image.getBoolean(0)


@pytest.mark.parametrize("kind", [DoubleImage, IntegerImage])
def test_multivariate_max_tree_filter_keeps_the_image_type(kind):
    image = kind(2, 1, 3)
    image.setDoubleArray(np.linspace(0.1, 0.9, 6))
    output = MMaxTreeIncrAttrOpening.invoke(image, MultiArea(1), Lexico())
    assert type(output) is kind
    assert output.getDoubleArray().tolist() == image.getDoubleArray().tolist()
