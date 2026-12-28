"""Sub-pixel, rank and reconstruction operators against brute force, and parameter limits."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest

from morpha import ByteImage, DoubleImage, GlobalException
from morpha._numerics import Point, Point2D
from morpha.algorithms.mm.gray.floating import (
    FloatingCovariance,
    FloatingOpeningBasedCovariance,
    GFloatingDilation,
    GFloatingErosion,
    GFloatingOpening,
)
from morpha.algorithms.mm.gray.GDMP import GDMP
from morpha.algorithms.mm.gray.geo.FastGrayReconstruction import FastGrayReconstruction
from morpha.algorithms.mm.gray.geo.GHMinima import GHMinima
from morpha.algorithms.mm.gray.GInterpolation import GInterpolation
from morpha.algorithms.mm.gray.GLambdaLeveling import GLambdaLeveling
from morpha.algorithms.mm.gray.GMedianMinimum import GMedianMinimum
from morpha.algorithms.mm.gray.GRankFilter import GRankFilter
from morpha.algorithms.mm.gray.path.GPathOpening import GPathOpening
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE


def _double(values: np.ndarray) -> DoubleImage:
    height, width = values.shape
    img = DoubleImage(width, height, 1)
    img.setDoubleArray(values.ravel())
    return img


def _pixels(img) -> np.ndarray:
    return img.getDoubleArray().reshape(img.getYDim(), img.getXDim())


def _bytes(values: np.ndarray) -> ByteImage:
    height, width = values.shape
    img = ByteImage(width, height, 1)
    img.setByteArray(values.ravel())
    return img


def _sample(f: np.ndarray, x: float, y: float) -> float | None:
    """Bilinear interpolation inside the image, None outside."""
    height, width = f.shape
    if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
        return None
    x0, y0 = math.floor(x), math.floor(y)
    x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
    a, b = x - x0, y - y0
    top = (1 - a) * f[y0, x0] + a * f[y0, x1]
    bottom = (1 - a) * f[y1, x0] + a * f[y1, x1]
    return (1 - b) * top + b * bottom


def _extremum(f: np.ndarray, offsets, pick) -> np.ndarray:
    """The extremum of the samples at ``x + offset``; a pixel with none keeps its value."""
    out = f.copy()
    for y, x in np.ndindex(f.shape):
        samples = [_sample(f, x + dx, y + dy) for dx, dy in offsets]
        samples = [s for s in samples if s is not None]
        if samples:
            out[y, x] = pick(samples)
    return out


# Whole, fractional on one axis only, and fractional on both.
OFFSETS = [
    [(1.0, 0.5)],
    [(-0.5, 1.0)],
    [(2.0, 0.0), (0.0, -1.0)],
    [(-1.25, 0.75), (0.5, 0.5), (1.0, -1.0)],
    [(9.5, 0.0)],
]


def _floating(offsets) -> FloatingFlatSE:
    se = FloatingFlatSE()
    se.center = Point2D(0.0, 0.0)
    se.coords = [Point2D(x, y) for x, y in offsets]
    return se


@pytest.mark.parametrize("offsets", OFFSETS)
@pytest.mark.parametrize("shape", [(5, 7), (1, 4), (4, 1)])
def test_floating_erosion_and_dilation(offsets, shape):
    f = np.random.default_rng(1).random(shape)
    se = _floating(offsets)
    mirrored = [(-x, -y) for x, y in offsets]
    np.testing.assert_allclose(
        _pixels(GFloatingErosion.invoke(_double(f), se)), _extremum(f, offsets, min), atol=1e-12
    )
    np.testing.assert_allclose(
        _pixels(GFloatingDilation.invoke(_double(f), se)), _extremum(f, mirrored, max), atol=1e-12
    )


@pytest.mark.parametrize("length, step", [(1, 1), (3, 1), (3, 2)])
def test_floating_covariances(length, step):
    f = np.random.default_rng(2).random((9, 8))
    plain, opened = [], []
    for i in range(length):
        r = i * step + 1
        se = FloatingFlatSE.circle(r, 8 * r)
        offsets = [(p.x, p.y) for p in se.getCoords()]
        # On a background of zeros, so that a sample outside the image is 0.
        eroded = _extremum(np.pad(f, r), offsets, min)[r:-r, r:-r]
        plain.append(eroded.sum() / f.sum())
        opened.append(_pixels(GFloatingOpening.invoke(_double(f), se)).sum() / f.sum())
    np.testing.assert_allclose(FloatingCovariance.invoke(_double(f), length, step), plain)
    np.testing.assert_allclose(
        FloatingOpeningBasedCovariance.invoke(_double(f), length, step), opened
    )


def test_median_minimum_with_a_one_sided_element():
    f = np.random.default_rng(3).integers(0, 256, (6, 7))
    se = FlatSE(3, 3, Point(0, 0))
    se.fillBoolean(False)
    for x, y in [(0, 0), (1, 0), (2, 1), (1, 2)]:
        se.setXYBoolean(x, y, True)
    expected = f.copy()
    for y, x in np.ndindex(f.shape):
        # The samples are those of the reflected element, as in a rank filter.
        values = sorted(
            f[y - p.y, x - p.x]
            for p in se.getCoords()
            if 0 <= y - p.y < f.shape[0] and 0 <= x - p.x < f.shape[1]
        )
        if values and values[len(values) // 2] > f[y, x]:
            expected[y, x] = values[0]
    got = GMedianMinimum.invoke(_bytes(f), se).getByteArray().reshape(f.shape)
    np.testing.assert_array_equal(got, expected)


def _reconstruct(marker: np.ndarray, mask: np.ndarray, connectivity: int) -> np.ndarray:
    """Geodesic dilation until stable."""
    current = np.minimum(marker, mask)
    while True:
        padded = np.pad(current, 1, constant_values=-1)
        grown = current.copy()
        for dx, dy in product((-1, 0, 1), repeat=2):
            if connectivity == 4 and dx and dy:
                continue
            height, width = current.shape
            grown = np.maximum(grown, padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width])
        grown = np.minimum(grown, mask)
        if np.array_equal(grown, current):
            return current
        current = grown


def _serpentine() -> np.ndarray:
    """A single winding corridor, which no pair of raster scans can fill."""
    mask = np.zeros((9, 9), np.int64)
    mask[::2, :] = 200
    mask[1::4, -1] = 200
    mask[3::4, 0] = 200
    return mask


@pytest.mark.parametrize("connectivity", [4, 8])
def test_reconstruction_along_a_winding_corridor(connectivity):
    base = _serpentine()
    for turns, flip in product(range(4), (False, True)):
        mask = np.rot90(base.T if flip else base, turns)
        for y, x in np.argwhere(mask)[[0, len(np.argwhere(mask)) // 2, -1]]:
            marker = np.zeros_like(mask)
            marker[y, x] = 150
            expected = _reconstruct(marker, mask, connectivity)
            got = FastGrayReconstruction.invoke(_bytes(marker), _bytes(mask), connectivity)
            np.testing.assert_array_equal(got.getByteArray().reshape(mask.shape), expected)
            # And by erosion, on the complements.
            got = FastGrayReconstruction.invoke(
                _bytes(255 - marker), _bytes(255 - mask), connectivity, True
            )
            np.testing.assert_array_equal(got.getByteArray().reshape(mask.shape), 255 - expected)


def test_path_opening_keeps_the_lowest_and_highest_levels():
    for level in (1, 255):
        f = np.zeros((5, 5), np.int64)
        f[2, :] = level
        got = GPathOpening.invoke(_bytes(f), 5).getByteArray().reshape(f.shape)
        np.testing.assert_array_equal(got, f)


def test_rank_is_within_the_element():
    img = ByteImage(4, 4, 1)
    se = FlatSE.square(3)
    GRankFilter.invoke(img, se, 0)
    GRankFilter.invoke(img, se, 8)
    for rank in (-1, 9):
        with pytest.raises(GlobalException):
            GRankFilter.invoke(img, se, rank)


@pytest.mark.parametrize(
    "call, allowed, rejected",
    [
        (lambda i, v: GHMinima.invoke(i, v), (1, 254), (0, 255)),
        (lambda i, v: GLambdaLeveling.invoke(i, i, FlatSE.square(3), v), (0, 254), (-1, 255)),
        (lambda i, v: GDMP.invoke(i, v), (1, 2), (0, -1)),
        (lambda i, v: GInterpolation.invoke(i, i, v), (0, 1), (-1,)),
    ],
)
def test_parameter_limits(call, allowed, rejected):
    img = _bytes(np.arange(16).reshape(4, 4))
    for value in allowed:
        call(img, value)
    for value in rejected:
        with pytest.raises(GlobalException):
            call(img, value)
