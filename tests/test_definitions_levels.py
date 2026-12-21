"""Exactness across image types: regional extrema, the integer view of bytes, centroids and
leveling.
"""

from __future__ import annotations

import numpy as np
import pytest

from morpha import ByteImage, IntegerImage, from_numpy
from morpha.algorithms.geometric import ImageCentroid
from morpha.algorithms.mm import gray, multi
from morpha.algorithms.mm.gray import geo
from morpha.algorithms import shape
from morpha.util.ordering import Lexico
from morpha.util.se.FlatSE import FlatSE
from morpha.util.Tools import Tools

RNG = np.random.default_rng(23)
INT_MIN, INT_MAX = -(2**31), 2**31 - 1
ONE_LEVEL = 1.0 / 255.0


def maxima_of(values: np.ndarray) -> np.ndarray:
    """Pixels of the 8-connected plateaus that have no higher neighbour."""
    ydim, xdim = values.shape
    seen = np.zeros(values.shape, bool)
    result = np.zeros(values.shape, bool)
    for start in np.ndindex(values.shape):
        if seen[start]:
            continue
        seen[start] = True
        plateau, stack, highest = [], [start], True
        while stack:
            y, x = stack.pop()
            plateau.append((y, x))
            for j in range(max(y - 1, 0), min(y + 2, ydim)):
                for i in range(max(x - 1, 0), min(x + 2, xdim)):
                    if values[j, i] > values[y, x]:
                        highest = False
                    elif values[j, i] == values[y, x] and not seen[j, i]:
                        seen[j, i] = True
                        stack.append((j, i))
        for p in plateau:
            result[p] = highest
    return result


EXTREMA_INPUTS = {
    "uint8": (RNG.integers(0, 5, (9, 11)) * 60).astype(np.uint8),
    "int32": RNG.integers(0, 5, (9, 11)).astype(np.int32),
    "close doubles": 0.5 + RNG.integers(0, 5, (9, 11)) * 1e-12,
    "outside [0, 1]": RNG.random((9, 11)) * 10.0 - 5.0,
    "constant": np.zeros((4, 5), np.uint8),
}


@pytest.mark.parametrize("name", EXTREMA_INPUTS)
def test_regional_extrema_are_exact(name):
    values = EXTREMA_INPUTS[name]
    signed = values.astype(np.float64)
    for operator, expected in (
        (geo.GRegionalMaxima, maxima_of(signed)),
        (geo.GRegionalMinima, maxima_of(-signed)),
    ):
        image = from_numpy(values)
        out = operator.invoke(image)
        assert type(out) is type(image)
        np.testing.assert_array_equal(
            out.getBooleanArray().reshape(values.shape), expected, operator.__name__
        )


def test_regional_maxima_of_bytes_are_marked_with_one_grey_level():
    values = EXTREMA_INPUTS["uint8"]
    out = geo.GRegionalMaxima.invoke(values)
    np.testing.assert_array_equal(out, maxima_of(values.astype(int)).astype(np.uint8))


@pytest.mark.parametrize("kind", [ByteImage, IntegerImage])
def test_the_views_of_every_grey_level_agree(kind):
    image = kind(256, 1)
    image.setByteArray(np.arange(256))
    for b in range(256):
        assert image.getByte(b) == b
        assert image.getDouble(b) == pytest.approx(b * ONE_LEVEL, abs=1e-15)
        assert image.getInt(b) == INT_MIN + b * 0x01010101
    assert image.getInt(0) == INT_MIN and image.getInt(255) == INT_MAX


@pytest.mark.parametrize("kind", [ByteImage, IntegerImage])
def test_setters_agree(kind):
    for b in (0, 1, 127, 128, 254, 255):
        written = [kind(1, 1) for _ in range(3)]
        written[0].setByte(0, b)
        written[1].setInt(0, INT_MIN + b * 0x01010101)
        written[2].setDouble(0, b * ONE_LEVEL)
        assert {image.getByte(0) for image in written} == {b}
    image = kind(1, 1)
    image.setByte(0, 256 + 7)  # bytes wrap
    assert image.getByte(0) == 7


def test_an_integer_level_reads_as_the_nearest_byte():
    levels = RNG.integers(INT_MIN, INT_MAX, 500).astype(np.int32)
    image = from_numpy(levels.reshape(1, -1))
    nearest = np.rint(255.0 * image.getDoubleArray()).astype(int)
    np.testing.assert_array_equal(image.getByteArray(), nearest)
    assert [image.getByte(i) for i in range(20)] == nearest[:20].tolist()


def shape_mask() -> np.ndarray:
    mask = np.zeros((14, 17), np.uint8)
    mask[2:9, 3:6] = 255
    mask[6:9, 3:12] = 255
    return mask


def test_the_centroid_is_not_rounded():
    mask = shape_mask()
    ys, xs = np.nonzero(mask)
    centre = ImageCentroid.invoke(mask)
    assert (centre.x, centre.y) == pytest.approx((xs.mean(), ys.mean()))
    cog = Tools.centerOfGravity(from_numpy(mask))
    assert (cog.x, cog.y) == pytest.approx((xs.mean(), ys.mean()))


CENTROID_FEATURES = {
    "Dispersion": (),
    "MeanDistanceToCentroid": (),
    "VarianceOfDistanceToCentroid": (),
    "BasicShapeStatistics": (),
    "CircularWidthFactor": (5,),
    "CircularWidthFactor2": (5,),
    "CircularWidthFactor3": (5,),
}


@pytest.mark.parametrize("name", CENTROID_FEATURES)
def test_centroid_features_do_not_change_under_mirroring(name):
    mask = shape_mask()
    feature = getattr(shape, name)
    expected = feature.invoke(mask, *CENTROID_FEATURES[name])
    for mirrored in (mask[:, ::-1], mask[::-1], mask.T):
        got = feature.invoke(mirrored.copy(), *CENTROID_FEATURES[name])
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


def leveled(image: np.ndarray, marker: np.ndarray, lam: float) -> np.ndarray:
    """The leveling by the 3x3 square, from its definition."""
    level = marker.copy()
    while True:
        padded = np.pad(level, 1, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        rise = np.minimum(image, windows.max((2, 3)))
        fall = np.maximum(image, windows.min((2, 3)))
        following = np.where(image - level > lam, rise, level)
        following = np.where(level - image > lam, fall, following)
        if np.array_equal(following, level):
            return level
        level = following


@pytest.mark.parametrize("lambda_", [0, 3])
@pytest.mark.parametrize("scale", [1.0, 1e-7, 8.0])
def test_leveling_keeps_the_values(scale, lambda_):
    image = (RNG.random((8, 9)) - 0.5) * scale
    marker = (RNG.random((8, 9)) - 0.5) * scale
    out = gray.GLambdaLeveling.invoke(image, marker, FlatSE.square(3), lambda_)
    np.testing.assert_array_equal(out, leveled(image, marker, lambda_ / 255.0 + 1e-12))


@pytest.mark.parametrize("lambda_", [0, 3])
def test_leveling_of_bytes_counts_whole_grey_levels(lambda_):
    image, marker = RNG.integers(0, 256, (2, 8, 9)).astype(np.uint8)
    out = gray.GLambdaLeveling.invoke(image, marker, FlatSE.square(3), lambda_)
    expected = leveled(image.astype(int), marker.astype(int), lambda_)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("se", [FlatSE.hollowSquare(3), FlatSE.square(3, 0, 0), FlatSE.hLine(3, 0)])
def test_leveling_ends_and_stays_between_image_and_marker(se):
    image, marker = RNG.integers(0, 256, (2, 8, 9)).astype(np.uint8)
    low, high = np.minimum(image, marker), np.maximum(image, marker)
    for out in (
        gray.GLambdaLeveling.invoke(image, marker, se, 0),
        multi.MLambdaLeveling.invoke(image, marker, se, Lexico(), 0),
    ):
        assert (out >= low).all() and (out <= high).all()


def test_leveling_leaves_its_marker_alone():
    image, marker = (from_numpy(a) for a in RNG.random((2, 5, 5)))
    before = marker.getDoubleArray()
    gray.GLambdaLeveling.invoke(image, marker, FlatSE.square(3), 0)
    np.testing.assert_array_equal(marker.getDoubleArray(), before)


@pytest.mark.parametrize("offset", [-2.0, 0.0, 2.0])
def test_h_minima_does_not_depend_on_the_range(offset):
    values = RNG.integers(0, 100, (9, 11))
    expected = geo.GHMinima.invoke(values.astype(np.uint8), 20)
    out = geo.GHMinima.invoke(values / 255.0 + offset, 20)
    np.testing.assert_allclose((out - offset) * 255.0, expected, rtol=0, atol=1e-9)
