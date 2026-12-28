"""Texture descriptors against brute force, and their layout over several channels."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morpha import ByteImage, DoubleImage
from morpha.algorithms import texture
from morpha.algorithms.mm.gray.connected.attribute.Area import Area
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrClosing import (
    GMaxTreeNonIncrAttrClosing,
)
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrOpening import (
    GMaxTreeNonIncrAttrOpening,
)
from morpha.algorithms.statistical.InvariantMoment import InvariantMoment
from morpha.algorithms.statistical.Variance import Variance
from morpha.algorithms.texture.AttributeProfile import MOMENT1, VARIANCE, VOLUME


def _bytes(values: np.ndarray) -> ByteImage:
    height, width = values.shape[:2]
    img = ByteImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setByteArray(values.ravel())
    return img


# ---------------------------------------------------------------------- several channels
CALLS = {
    "AreaGranulometry": lambda t, i: t.invoke(i, 3, 2, 0),
    "CircularGranulometry": lambda t, i: t.invoke(i, 2, 1, 0),
    "LineGranulometry": lambda t, i: t.invoke(i, 2, 0),
    "MorphologicalCovariance": lambda t, i: t.invoke(i, 2),
    "MorphologicalCovarianceFFT": lambda t, i: t.invoke(i, 2),
    "SpatialCircularGranulometry": lambda t, i: t.invoke(i, 2, 1, 1, 1),
    "SpatialCircularGranulometryFFT": lambda t, i: t.invoke(i, 2, 1, 1, 1),
    "SpatialLineGranulometry": lambda t, i: t.invoke(i, 2, 1, 0, 1),
    "SpatialMorphologicalCovariance": lambda t, i: t.invoke(i, 2, 1, 1),
    "SpatialMorphologicalCovarianceFFT": lambda t, i: t.invoke(i, 2, 1, 1),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_channels_are_described_one_after_another(name):
    module = __import__(f"morpha.algorithms.texture.{name}", fromlist=[name])
    values = np.random.default_rng(16).integers(0, 256, (7, 8, 3))
    together = CALLS[name](getattr(module, name), _bytes(values))
    alone = [CALLS[name](getattr(module, name), _bytes(values[..., c])) for c in range(3)]
    np.testing.assert_allclose(together, np.concatenate(alone), rtol=1e-12)


@pytest.mark.parametrize("valuation", [None, VOLUME, VARIANCE, MOMENT1])
def test_attribute_profile_values_the_filtered_images(valuation):
    values = np.random.default_rng(17).integers(0, 8, (6, 7, 2)) * 30
    criteria = [Area(2), Area(5), Area(9)]

    def value(img) -> float:
        if valuation == VARIANCE:
            return Variance.invoke(img)
        if valuation == MOMENT1:
            return InvariantMoment().preprocess(img, 1)[0]
        return float(img.getDoubleArray().sum())

    expected = []
    for c in range(2):
        channel = _bytes(values[..., c])
        for operator in (GMaxTreeNonIncrAttrOpening, GMaxTreeNonIncrAttrClosing):
            for criterion in criteria:
                filtered = operator.invoke(
                    channel, criterion, GMaxTreeNonIncrAttrOpening.SUBTRACTIVE
                )
                expected.append(value(filtered) / value(channel))
    got = texture.AttributeProfile.invoke(_bytes(values), criteria, valuation)
    np.testing.assert_allclose(got, expected)


# ---------------------------------------------------------------------- tree profile
@pytest.mark.parametrize("size", [1, 2, 7])
def test_component_area_ratios(size):
    values = np.random.default_rng(18).integers(0, 5, (7, 6))
    # The components of the upper level sets, each with the smallest one that strictly holds it.
    components = set()
    for level in np.unique(values):
        remaining = set(zip(*np.nonzero(values >= level)))
        while remaining:
            stack = [remaining.pop()]
            found = set(stack)
            while stack:
                y, x = stack.pop()
                near = {(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)} & remaining
                remaining -= near
                found |= near
                stack.extend(near)
            components.add(frozenset(found))
    expected = np.zeros(size)
    for node in components:
        above = [len(other) for other in components if node < other]
        ratio = len(node) / min(above) if above else 1.0
        expected[min(max(math.ceil(ratio * size), 1), size) - 1] += 1
    got = texture.CCBasedAreaProfile.invoke(_bytes(values), size)
    np.testing.assert_allclose(got, expected / len(components))


# ---------------------------------------------------------------------- orientation
@pytest.mark.parametrize("mask", [3, 5])
@pytest.mark.parametrize("shape", [(6, 7), (3, 3), (2, 5)])
def test_orientation_map_averages_squared_gradients(shape, mask):
    f = np.random.default_rng(19).random(shape)
    height, width = shape
    doubled = np.zeros((2, height, width))
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            dx, dy = f[y, x - 1] - f[y, x + 1], f[y - 1, x] - f[y + 1, x]
            angle = 2 * (math.atan2(dy, dx) + math.pi)
            doubled[:, y, x] = (dx * dx + dy * dy) * np.array([math.sin(angle), math.cos(angle)])
    expected = np.zeros(shape)
    r = mask // 2
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            s, c = doubled[:, max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1].sum(axis=(1, 2))
            expected[y, x] = (math.atan2(s, c) + math.pi) / (2 * math.pi)
    img = DoubleImage(width, height, 1)
    img.setDoubleArray(f.ravel())
    got = texture.OrientationMap.invoke(img, mask).getDoubleArray().reshape(shape)
    np.testing.assert_allclose(got, expected, atol=1e-9)


# ---------------------------------------------------------------------- textons
def _textons(rgb: np.ndarray) -> list[float]:
    """Liu et al. (2010): colour and orientation co-occurrences at distance 1."""
    height, width = rgb.shape[:2]
    padded = np.pad(rgb.astype(float), ((1, 1), (1, 1), (0, 0)), "edge")
    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    orientation = np.zeros((height, width), int)
    for y, x in np.ndindex(height, width):
        window = padded[y : y + 3, x : x + 3]
        a = np.array([(window[..., c] * sobel.T).sum() for c in range(3)])
        b = np.array([(window[..., c] * sobel).sum() for c in range(3)])
        cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-4)
        orientation[y, x] = min(int(math.degrees(math.acos(cosine)) // 10), 17)
    levels = rgb // 64
    colour = 16 * levels[..., 0] + 4 * levels[..., 1] + levels[..., 2]
    texton = np.zeros((height, width), int)
    for y in range(0, height - 1, 2):
        for x in range(0, width - 1, 2):
            (a, b), (c, d) = colour[y : y + 2, x : x + 2]
            if a == d or c == b or a == b or a == c:
                texton[y : y + 2, x : x + 2] = colour[y : y + 2, x : x + 2]
    histogram = np.zeros(82)
    for y, x in np.ndindex(height, width):
        # Each pair once: below, right, and both diagonals, counted at the upper pixel.
        for first, second in [
            ((y, x), (y + 1, x)),
            ((y, x), (y, x + 1)),
            ((y, x), (y + 1, x + 1)),
            ((y, x + 1), (y + 1, x)),
        ]:
            if max(first[0], second[0]) >= height or max(first[1], second[1]) >= width:
                continue
            if orientation[first] == orientation[second]:
                histogram[texton[first]] += 1
            if texton[first] == texton[second]:
                histogram[64 + orientation[first]] += 1
    return list(histogram / 4)


@pytest.mark.parametrize("shape", [(8, 8), (7, 9), (2, 2), (1, 6), (6, 1)])
def test_multi_texton_histogram(shape):
    rng = np.random.default_rng(20)
    for levels in (2, 4, 256):
        rgb = rng.integers(0, levels, (*shape, 3)) * (255 // (levels - 1))
        got = texture.MultiTextonHistogram.invoke(_bytes(rgb))
        np.testing.assert_allclose(got, _textons(rgb))
