"""Path, colour and multivariate operators against brute force."""

from __future__ import annotations

from functools import cache
from itertools import product

import numpy as np
import pytest

from morpha import BooleanImage, ByteImage, DoubleImage, GlobalException
from morpha._numerics import Point
from morpha.algorithms.mm.binary.attribute.BAreaClosing import BAreaClosing
from morpha.algorithms.mm.binary.attribute.BAreaOpening import BAreaOpening
from morpha.algorithms.mm.binary.DistanceTransform import CHESSBOARD, DistanceTransform
from morpha.algorithms.mm.binary.FeatureTransform import FeatureTransform
from morpha.algorithms.mm.binary.path.BPathOpening import BPathOpening
from morpha.algorithms.mm.gray.GInternGradient import GInternGradient
from morpha.algorithms.mm.gray.GLambdaLeveling import GLambdaLeveling
from morpha.algorithms.mm.multi.geo.MFastReconstruction import MFastReconstruction
from morpha.algorithms.mm.multi.MDMP import MDMP
from morpha.algorithms.mm.multi.MLambdaLeveling import MLambdaLeveling
from morpha.algorithms.mm.multi.MHSYMaxGradient import MHSYMaxGradient
from morpha.algorithms.mm.multi.MRankFilter import MRankFilter
from morpha.algorithms.mm.multi.MSaturationWeightedColorGradient import (
    MSaturationWeightedColorGradient,
)
from morpha.util.ordering.Lexico import Lexico
from morpha.util.se.FlatSE import FlatSE


def _boolean(values: np.ndarray) -> BooleanImage:
    height, width = values.shape[:2]
    img = BooleanImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setBooleanArray(values.ravel())
    return img


def _double(values: np.ndarray) -> DoubleImage:
    height, width = values.shape[:2]
    img = DoubleImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setDoubleArray(values.ravel())
    return img


def _bytes(values: np.ndarray) -> ByteImage:
    height, width = values.shape[:2]
    img = ByteImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setByteArray(values.ravel())
    return img


def _one_sided() -> FlatSE:
    se = FlatSE(3, 3, Point(0, 0))
    se.fillBoolean(False)
    for x, y in [(0, 0), (1, 0), (2, 1), (1, 2)]:
        se.setXYBoolean(x, y, True)
    return se


# ---------------------------------------------------------------------- path opening
# The three steps of each path orientation, as (dx, dy).
ORIENTATIONS = [
    [(-1, -1), (0, -1), (1, -1)],
    [(1, -1), (1, 0), (1, 1)],
    [(0, -1), (1, -1), (1, 0)],
    [(0, 1), (1, 1), (1, 0)],
]


def _longest_paths(mask: np.ndarray) -> np.ndarray:
    """The pixels of the longest path through each foreground pixel, over the orientations."""
    height, width = mask.shape
    longest = np.zeros(mask.shape, int)
    for steps in ORIENTATIONS:

        @cache
        def reach(x, y, sign, steps=tuple(steps)):
            following = [(x + sign * dx, y + sign * dy) for dx, dy in steps]
            return 1 + max(
                (
                    reach(u, v, sign)
                    for u, v in following
                    if 0 <= u < width and 0 <= v < height and mask[v, u]
                ),
                default=0,
            )

        for y, x in np.argwhere(mask):
            through = reach(int(x), int(y), 1) + reach(int(x), int(y), -1) - 1
            longest[y, x] = max(longest[y, x], through)
    return longest


@pytest.mark.parametrize("shape", [(6, 7), (1, 6), (6, 1), (9, 4)])
def test_path_opening_keeps_the_pixels_of_long_paths(shape):
    rng = np.random.default_rng(5)
    for density in (0.3, 0.6, 0.85):
        mask = rng.random(shape) < density
        longest = _longest_paths(mask)
        for length in range(1, 9):
            got = BPathOpening.invoke(_boolean(mask), length).getBooleanArray().reshape(shape)
            np.testing.assert_array_equal(got, mask & (longest >= length))


# ---------------------------------------------------------------------- colour gradients
def _neighbours(se: FlatSE, x: int, y: int, shape) -> list[tuple[int, int]]:
    height, width = shape
    return [
        (x + p.x, y + p.y) for p in se.getCoords() if 0 <= x + p.x < width and 0 <= y + p.y < height
    ]


def _hue_distance(a: float, b: float) -> float:
    return 2 * min(abs(a - b), 1 - abs(a - b))


@pytest.mark.parametrize("shape", [(5, 6), (1, 4), (4, 1)])
@pytest.mark.parametrize("se", [_one_sided(), FlatSE.square(3)], ids=["one-sided", "square"])
def test_colour_gradients(se, shape):
    hsy = np.random.default_rng(6).random((*shape, 3))
    img = _double(hsy)
    hue, sat, lum = hsy[..., 0], hsy[..., 1], hsy[..., 2]

    def sigmoid(s):
        return 1 + np.exp(-10 * (s - 0.35))

    weighted = np.zeros(shape)
    blended = np.zeros(shape)
    for y, x in np.ndindex(shape):
        near = _neighbours(se, x, y, shape)
        weighted[y, x] = (
            max(
                (_hue_distance(hue[y, x], hue[v, u]) / (sigmoid(sat[v, u]) * sigmoid(sat[y, x])))
                for u, v in near
            )
            if near
            else 0.0
        )
        if near:
            luminance = max(abs(lum[y, x] - lum[v, u]) for u, v in near)
            chroma = max(_hue_distance(hue[y, x], hue[v, u]) for u, v in near)
            blended[y, x] = luminance * (1 - sat[y, x]) + chroma * sat[y, x]

    for channel in (1, 2):
        gradient = GInternGradient.invoke(img.getChannel(channel), se)
        weighted = np.maximum(weighted, gradient.getDoubleArray().reshape(shape))

    for operator, expected in [
        (MHSYMaxGradient, weighted),
        (MSaturationWeightedColorGradient, blended),
    ]:
        want = ByteImage(shape[1], shape[0], 1)
        want.setDoubleArray(expected.ravel())
        got = operator.invoke(img, se)
        np.testing.assert_array_equal(got.getByteArray(), want.getByteArray())


# ---------------------------------------------------------------------- multivariate
def test_vector_rank_filter_replicates_the_border():
    values = np.random.default_rng(7).integers(0, 4, (5, 6, 3)) / 3
    se = _one_sided()
    offsets = [(p.x, p.y) for p in se.getCoords()]
    for rank in range(len(offsets)):
        expected = np.zeros_like(values)
        for y, x in np.ndindex(values.shape[:2]):
            samples = sorted(
                tuple(values[min(max(y - dy, 0), 4), min(max(x - dx, 0), 5)]) for dx, dy in offsets
            )
            expected[y, x] = samples[rank]
        got = MRankFilter.invoke(_double(values), se, Lexico(), rank)
        np.testing.assert_array_equal(got.getDoubleArray().reshape(values.shape), expected)
    for rank in (-1, len(offsets)):
        with pytest.raises(GlobalException):
            MRankFilter.invoke(_double(values), se, Lexico(), rank)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_vector_reconstruction_along_a_winding_corridor(connectivity):
    mask = np.zeros((9, 9))
    mask[::2, :] = 0.75
    mask[1::4, -1] = 0.75
    mask[3::4, 0] = 0.75
    for turns, flip in product(range(4), (False, True)):
        corridor = np.rot90(mask.T if flip else mask, turns)
        marker = np.zeros_like(corridor)
        y, x = np.argwhere(corridor)[len(np.argwhere(corridor)) // 3]
        marker[y, x] = 0.5
        expected = np.where(corridor > 0, 0.5, 0.0)
        got = MFastReconstruction.invoke(
            _double(np.dstack([marker] * 3)),
            _double(np.dstack([corridor] * 3)),
            connectivity,
            False,
            Lexico(),
        )
        np.testing.assert_array_equal(got.getDoubleArray().reshape(9, 9, 3)[..., 0], expected)


@pytest.mark.parametrize("se", [_one_sided(), FlatSE.square(3)], ids=["one-sided", "square"])
def test_vector_leveling_of_equal_channels_is_the_gray_one(se):
    rng = np.random.default_rng(9)
    for level in (0, 1, 40):
        image, marker = rng.integers(0, 256, (2, 6, 7))
        gray = GLambdaLeveling.invoke(_bytes(image), _bytes(marker), se, level).getByteArray()
        colour = MLambdaLeveling.invoke(
            _bytes(np.dstack([image] * 3)), _bytes(np.dstack([marker] * 3)), se, Lexico(), level
        )
        np.testing.assert_array_equal(colour.getByteArray()[::3], gray)


def test_a_profile_has_an_opening_and_a_closing_for_each_size():
    img = ByteImage(5, 5, 3)
    img.setByteArray(np.random.default_rng(8).integers(0, 256, 75))
    for size in (1, 2):
        profile = MDMP.invoke(img, size, Lexico())
        assert len(profile) == 2 * size and all(p is not None for p in profile)
    for size in (0, -1):
        with pytest.raises(GlobalException):
            MDMP.invoke(img, size, Lexico())


# ---------------------------------------------------------------------- binary
@pytest.mark.parametrize("operator, value", [(BAreaOpening, True), (BAreaClosing, False)])
def test_area_filters_remove_components_below_the_area_in_each_channel(operator, value):
    # Components of 1, 2 and 3 pixels in one channel, of 4 in the other.
    mask = np.zeros((5, 8, 2), bool)
    mask[0, 0, 0] = True
    mask[0, 3:5, 0] = True
    mask[3, 1:4, 0] = True
    mask[1:3, 5:7, 1] = True
    image = mask if value else ~mask
    sizes = np.zeros(mask.shape, int)
    for cells, c in [
        ([(0, 0)], 0),
        ([(0, 3), (0, 4)], 0),
        ([(3, 1), (3, 2), (3, 3)], 0),
        ([(1, 5), (1, 6), (2, 5), (2, 6)], 1),
    ]:
        for y, x in cells:
            sizes[y, x, c] = len(cells)
    for area in range(1, 6):
        removed = mask & (sizes < area)
        expected = image ^ removed
        got = operator.invoke(_boolean(image), area).getBooleanArray().reshape(mask.shape)
        np.testing.assert_array_equal(got, expected)


def test_distances_saturate_at_255():
    # The outside of the image is background, so only a large image reaches past 255.
    side = 513
    got = DistanceTransform.invoke(_boolean(np.ones((side, side), bool)), CHESSBOARD)
    steps = np.minimum(np.arange(1, side + 1), np.arange(side, 0, -1))
    expected = np.minimum(np.minimum.outer(steps, steps), 255)
    np.testing.assert_array_equal(got.getByteArray().reshape(side, side), expected)

    line = np.zeros((1, 300), bool)
    line[0, 0] = True
    got = FeatureTransform.invoke(_boolean(line), CHESSBOARD).getByteArray()
    np.testing.assert_array_equal(got, np.minimum(np.arange(300), 255))
