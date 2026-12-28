"""Colour descriptors and conversions against brute force."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest

from morpha import ByteImage, DoubleImage, GlobalException
from morpha.algorithms import color, conversion


def _bytes(values: np.ndarray) -> ByteImage:
    height, width = values.shape[:2]
    img = ByteImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setByteArray(values.ravel())
    return img


def _double(values: np.ndarray) -> DoubleImage:
    height, width = values.shape[:2]
    img = DoubleImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setDoubleArray(values.ravel())
    return img


# ---------------------------------------------------------------------- colour moments
def _moment(rgb: np.ndarray, p: int, q: int, powers) -> float:
    """The generalised colour moment of Mindru et al., with coordinates from 1."""
    y, x = np.indices(rgb.shape[:2]) + 1
    return float((x**p * y**q * np.prod(rgb ** np.array(powers), axis=2)).sum())


R, G, B, ONE = (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)
# The invariants det / (m00[a] m00[b] m00): the pairs (a, b) of the columns, in output order.
DETERMINANTS = [
    (R, G),
    (R, B),
    (G, B),
    (R, (2, 0, 0)),
    (G, (0, 2, 0)),
    (B, (0, 0, 2)),
    (R, (1, 1, 0)),
    (R, (1, 0, 1)),
    (G, (0, 1, 1)),
    (G, (1, 1, 0)),
    (B, (1, 0, 1)),
    (B, (0, 1, 1)),
    (R, (0, 2, 0)),
    (G, (0, 0, 2)),
    ((2, 0, 0), B),
]


def test_colour_moment_invariants():
    values = np.random.default_rng(21).integers(0, 256, (5, 7, 3))
    rgb = values / 255.0
    m = {
        (p, q, powers): _moment(rgb, p, q, powers)
        for p, q in [(0, 0), (0, 1), (1, 0)]
        for powers in product(range(3), repeat=3)
    }

    def plain(powers) -> float:
        return m[0, 0, powers]

    expected = [
        plain(tuple(2 * v for v in channel)) * plain(ONE) / plain(channel) ** 2
        for channel in (R, G, B)
    ]
    for a, b in [(R, G), (R, B), (G, B)]:
        both = tuple(i + j for i, j in zip(a, b))
        expected.append(plain(both) * plain(ONE) / (plain(a) * plain(b)))
    for a, b in DETERMINANTS:
        matrix = [[m[p, q, powers] for powers in (a, b, ONE)] for p, q in [(1, 0), (0, 1), (0, 0)]]
        expected.append(np.linalg.det(matrix) / (plain(a) * plain(b) * plain(ONE)))
    got = color.ColorMomentInvariants.invoke(_bytes(values))
    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9)


def test_colour_moments():
    values = np.random.default_rng(22).integers(0, 256, (5, 7, 3))
    powers = [R, G, B, (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    expected = [
        _moment(values / 255.0, p, q, each) / 35
        for p, q in [(0, 0), (0, 1), (1, 0)]
        for each in powers
    ]
    np.testing.assert_allclose(color.ColorMoments.invoke(_bytes(values)), expected)


# ---------------------------------------------------------------------- quantisation
def _hue_bin(degrees: int, edges) -> int:
    """The first sector holding ``degrees``; sector 0 wraps around 0."""
    if degrees >= edges[-1] or degrees <= edges[0]:
        return 0
    return next(i for i in range(1, len(edges)) if degrees <= edges[i])


SEVEN = [22, 45, 70, 155, 186, 278, 330]
EIGHT = [22, 45, 70, 110, 155, 186, 278, 330]


@pytest.mark.parametrize(
    "name, edges, step",
    [
        ("NonUniformHSY733", SEVEN, 86),
        ("NonUniformHSY744", SEVEN, 64),
        ("NonUniformHSY833", EIGHT, 86),
    ],
)
def test_non_uniform_quantisation_of_every_byte(name, edges, step):
    levels = np.arange(256)
    values = np.dstack([levels, levels, levels[::-1]]).reshape(16, 16, 3)
    got = getattr(conversion, name).invoke(_bytes(values)).getByteArray().reshape(-1, 3)
    for (h, s, y), out in zip(values.reshape(-1, 3).tolist(), got.tolist()):
        assert out == [_hue_bin(int(h * (360.0 / 255.0)), edges), s // step, y // step]


def test_quantisation_from_rgb():
    values = np.random.default_rng(23).integers(0, 256, (200, 200, 3))
    got = conversion.RGB2NUHSY733.invoke(_bytes(values)).getByteArray().reshape(-1, 3)
    for (r, g, b), out in zip((values.reshape(-1, 3) / 255.0).tolist(), got.tolist()):
        hue = math.atan2(math.sqrt(3) / 2 * (g - b), r - 0.5 * g - 0.5 * b) % math.tau
        sat = max(r, g, b) - min(r, g, b)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        assert out == [
            _hue_bin(math.floor(round(hue / math.tau * 360.0, 9)), SEVEN),
            math.floor(round(255 * sat / 86, 9)),
            math.floor(round(255 * luma / 86, 9)),
        ]


def test_a_hue_of_exactly_330_degrees_is_in_the_first_sector():
    # The hue is 330 degrees exactly when red and green lie equally far above and below blue.
    pixels = np.array(
        [(b + d, b - d, b) for b in range(256) for d in range(1, min(b, 255 - b) + 1)]
    )
    got = conversion.RGB2NUHSY733.invoke(_bytes(pixels.reshape(1, -1, 3))).getByteArray()
    assert len(pixels) == 16256 and not got.reshape(-1, 3)[:, 0].any()


# ---------------------------------------------------------------------- conversions
def test_one_pixel_conversions_agree_with_the_image_ones():
    grid = [0.0, 0.005, 0.2, 0.5, 1.0]
    triples = np.array(list(product(grid, repeat=3)))
    image = _double(triples.reshape(5, 25, 3))
    hsy = conversion.RGB2HSY.invoke(image).getDoubleArray().reshape(-1, 3)
    lab = conversion.XYZ2LAB.invoke(image).getDoubleArray().reshape(-1, 3)
    np.testing.assert_allclose([conversion.RGB2HSY.convert(*t) for t in triples], hsy, atol=1e-12)
    np.testing.assert_allclose([conversion.XYZ2LAB.convert(*t) for t in triples], lab, atol=1e-9)
    with pytest.warns(DeprecationWarning):
        back = [conversion.LAB2XYZ.convert(*t) for t in lab]
    np.testing.assert_allclose(back, triples, atol=1e-6)
    np.testing.assert_allclose(
        conversion.LAB2XYZ.invoke(_double(lab.reshape(5, 25, 3))).getDoubleArray(),
        triples.ravel(),
        atol=1e-6,
    )


def test_yuv_to_rgb_rounds_and_clips():
    yuv = np.array(list(product([0.0, 0.3, 1.0], [-0.6, 0.0, 0.2, 0.6], [-0.7, 0.0, 0.7])))
    got = conversion.YUV2RGB.invoke(_double(yuv.reshape(6, 6, 3))).getByteArray().reshape(-1, 3)
    for (y, u, v), out in zip(yuv.tolist(), got.tolist()):
        rgb = (y + 1.14 * v, y - 0.395 * u - 0.581 * v, y + 2.032 * u)
        assert out == [min(max(math.floor(c * 255 + 0.5), 0), 255) for c in rgb]


def test_grey_pixels_have_black_chromaticity():
    values = np.array([[[0, 0, 0], [10, 20, 30]]])
    got = conversion.RGB2cRGB.invoke(_bytes(values)).getDoubleArray()
    np.testing.assert_allclose(got, [0, 0, 0, 1 / 6, 1 / 3, 1 / 2])


def test_hue_is_rendered_a_quarter_turn_back():
    hues = np.array([[0.0, 0.3], [0.6, 0.9]])
    hsy = np.dstack([hues - 0.25, np.full((2, 2), 0.8), np.full((2, 2), 0.6)])
    expected = conversion.HSY2RGB.invoke(_double(hsy))
    got = conversion.Angular2Color.invoke(_double(hues))
    np.testing.assert_array_equal(got.getByteArray(), expected.getByteArray())


def test_dark_and_grey_pixels_are_far_from_every_colour():
    # Saturation and luma of 0.1 and less, and just above.
    hsy = np.array([[[0.0, 0.5, 0.1], [0.0, 0.1, 0.5], [0.0, 0.11, 0.11]]])
    got = conversion.DistanceFromHSYColor.invoke(_double(hsy), 1.0, 0.0, 0.0).getDoubleArray()
    sigma = 1 / (1 + math.exp(-10 * (0.11 - 0.35)))
    np.testing.assert_allclose(got, [1.0, 1.0, abs(0.11 - 0.299) * (1 - sigma)])


# ---------------------------------------------------------------------- histograms
def test_border_and_interior_colours():
    rng = np.random.default_rng(24)
    values = np.repeat(np.repeat(rng.integers(0, 256, (3, 4, 3)), 4, 0), 4, 1)
    values[2, 2] = values[1, 1] // 64 * 64 + 63  # the same colour of the 64
    values[5, 6] = 64
    q = values // 64
    index = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    height, width = index.shape
    expected = np.zeros(128)
    for y, x in np.ndindex(index.shape):
        interior = 0 < y < height - 1 and 0 < x < width - 1
        interior = interior and all(
            index[y + dy, x + dx] == index[y, x] for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]
        )
        expected[(0 if interior else 64) + index[y, x]] += 1
    np.testing.assert_allclose(color.BIC.invoke(_bytes(values)), expected / index.size)


@pytest.mark.parametrize("shape", [(12, 9), (256, 512)])
def test_colour_structure_counts_the_windows_holding_each_colour(shape):
    values = np.random.default_rng(25).integers(0, 256, (*shape, 3))
    values[::2, ::2] //= 4  # the sampled pixels differ from the others
    q = values // 64
    # The structuring element spreads as the image passes 2**17 pixels (equation 8).
    step = 2 if shape == (256, 512) else 1
    colors = (q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2])[::step, ::step]
    windows = np.lib.stride_tricks.sliding_window_view(colors, (8, 8))
    expected = np.array([(windows == c).any(axis=(2, 3)).mean() for c in range(64)])
    np.testing.assert_allclose(color.ColorStructureRGB64.invoke(_bytes(values)), expected)


@pytest.mark.parametrize("bad", [(7, 0, 0), (0, 3, 0), (0, 0, 3)])
def test_the_autocorrelogram_takes_only_quantised_pixels(bad):
    color.AutoCorrelogramHSY733.invoke(_bytes(np.full((3, 3, 3), 0) + (6, 2, 2)))
    with pytest.raises(GlobalException):
        color.AutoCorrelogramHSY733.invoke(_bytes(np.full((3, 3, 3), 0) + bad))
