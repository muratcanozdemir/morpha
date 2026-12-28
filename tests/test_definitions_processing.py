"""Filters, geometry, Hough transforms, histograms and file formats against their definitions."""

from __future__ import annotations

import importlib
import math
import random
import struct
import warnings
from itertools import combinations

import numpy as np
import pytest

from morpha import ByteImage, DoubleImage, GlobalException, Point
from morpha.algorithms import geometric, histogram, hough, io, linear, noise
from morpha.algorithms.frequential.DFT2D import DFT2D
from morpha.algorithms.geometric._quickhull import quickhull
from morpha.algorithms.histogram.SaturationWeightedHueHistogram import _FLOOR
from morpha.algorithms.linear.Canny import _suppress
from morpha.algorithms.mm.gray.GExternGradient import GExternGradient
from morpha._numerics import det_cos, det_sin
from morpha.util.se import FlatSE, NonFlatSE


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


# ---------------------------------------------------------------------- convex hull
def _inside(p, corners) -> bool:
    """Whether ``p`` is in the segment or triangle of ``corners``."""

    def side(a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    if len(corners) == 2:
        a, b = corners
        return side(a, b) == 0 and min(a, b) <= p <= max(a, b)
    a, b, c = corners
    sides = [side(a, b), side(b, c), side(c, a)]
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return area != 0 and (all(s >= 0 for s in sides) or all(s <= 0 for s in sides))


@pytest.mark.parametrize("seed", range(40))
def test_the_hull_is_the_extreme_points_in_turning_order(seed):
    rng = np.random.default_rng(seed)
    points = sorted({tuple(p) for p in rng.integers(0, 5, (3 + seed % 8, 2)).tolist()})
    extreme = [
        p
        for p in points
        if not any(
            _inside(p, corners)
            for size in (2, 3)
            for corners in combinations([q for q in points if q != p], size)
        )
    ]
    hull = [(p.x, p.y) for p in quickhull([Point(*p) for p in points])]
    if len(points) < 3:
        assert hull == points
        return
    assert sorted(hull) == extreme and hull[0] == points[0]
    n = len(hull)
    if n > 2:
        for i in range(n):
            (ax, ay), (bx, by), (cx, cy) = (hull[(i + k) % n] for k in range(3))
            assert (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) > 0


# ---------------------------------------------------------------------- resampling
def _lagrange(t: float) -> list[float]:
    """The weights of the cubic through the samples at -1, 0, 1 and 2."""
    nodes = (-1, 0, 1, 2)
    return [math.prod((t - m) / (n - m) for m in nodes if m != n) for n in nodes]


@pytest.mark.parametrize("ratios", [(2.5, 1.7), (0.5, 0.75), (0.2, 3.0), (1.0, 0.25)])
@pytest.mark.parametrize("method", [0, 1, 2])
def test_resampling(ratios, method):
    f = np.random.default_rng(28).random((4, 5)) * 3 - 1
    width, height = int(round(5 * ratios[0], 9)), int(round(4 * ratios[1], 9))
    expected = np.zeros((height, width))
    for y, x in np.ndindex(height, width):
        sx, sy = x / ratios[0], y / ratios[1]
        if method == 0:
            expected[y, x] = f[int(round(sy, 9)), int(round(sx, 9))]
            continue
        k, left = math.floor(sy), math.floor(sx)
        if method == 1:
            offsets, wy, wx = (0, 1), [1 - (sy - k), sy - k], [1 - (sx - left), sx - left]
        else:
            offsets, wy, wx = (-1, 0, 1, 2), _lagrange(sy - k), _lagrange(sx - left)
        expected[y, x] = sum(
            a * b * f[min(max(k + i, 0), 3), min(max(left + j, 0), 4)]
            for i, a in zip(offsets, wy)
            for j, b in zip(offsets, wx)
        )
    if method == 2:
        expected = np.clip(expected, min(f.min(), 0), max(f.max(), 1))
    got = geometric.Resample.invoke(_double(f), *ratios, method)
    np.testing.assert_allclose(got.getDoubleArray().reshape(height, width), expected, atol=1e-12)


@pytest.mark.parametrize("ratios", [(0.0, 1.0), (1.0, 0.0), (0.1, 1.0)])
def test_resampling_to_nothing_is_refused(ratios):
    with pytest.raises(GlobalException):
        geometric.Resample.invoke(_double(np.zeros((4, 5))), *ratios, 0)


@pytest.mark.parametrize("theta", [17.0, 45.0, 120.0, 200.0, 333.0])
@pytest.mark.parametrize("interpolation", ["NEAREST_NEIGHBOR", "BILINEAR"])
def test_rotation_samples_only_within_half_a_pixel(theta, interpolation):
    f = np.random.default_rng(29).random((5, 8)) + 1
    cos, sin = det_cos(theta * math.pi / 180), det_sin(theta * math.pi / 180)
    width = math.ceil(8 * abs(cos) + 5 * abs(sin) - 1e-9)
    height = math.ceil(8 * abs(sin) + 5 * abs(cos) - 1e-9)
    expected = np.zeros((height, width))
    for y, x in np.ndindex(height, width):
        dx, dy = x - (width - 1) / 2, y - (height - 1) / 2
        sx, sy = dx * cos + dy * sin + 3.5, -dx * sin + dy * cos + 2.0
        if not (-0.5 < sx < 7.5 and -0.5 < sy < 4.5):
            continue
        sx, sy = min(max(sx, 0), 7), min(max(sy, 0), 4)
        if interpolation == "NEAREST_NEIGHBOR":
            expected[y, x] = f[math.floor(sy + 0.5), math.floor(sx + 0.5)]
            continue
        x0, y0 = int(sx), int(sy)
        a, b = sx - x0, sy - y0
        for i, wy in ((y0, 1 - b), (min(y0 + 1, 4), b)):
            for j, wx in ((x0, 1 - a), (min(x0 + 1, 7), a)):
                expected[y, x] += wy * wx * f[i, j]
    mode = getattr(geometric.Rotation, interpolation)
    got = geometric.Rotation.invoke(_double(f), theta, mode)
    np.testing.assert_allclose(got.getDoubleArray().reshape(height, width), expected, atol=1e-12)


def test_cropping_takes_corners_on_the_border_and_none_beyond():
    f = np.arange(20.0).reshape(4, 5)
    for a, b in [((0, 0), (5, 4)), ((5, 4), (0, 0))]:
        got = geometric.Crop.invoke(_double(f), Point(*a), Point(*b))
        np.testing.assert_array_equal(got.getDoubleArray(), f.ravel())
    got = geometric.Crop.invoke(_double(f), Point(5, 4), Point(4, 3))
    assert got.getDoubleArray().tolist() == [19.0]
    for bad in [(-1, 1), (6, 1), (1, -1), (1, 5)]:
        for a, b in [(bad, (2, 2)), ((2, 2), bad)]:
            with pytest.raises(GlobalException, match="outside|bounds|within"):
                geometric.Crop.invoke(_double(f), Point(*a), Point(*b))


# ---------------------------------------------------------------------- filters
@pytest.mark.parametrize("seed", range(20))
def test_only_the_ridges_across_the_gradient_survive(seed):
    rng = np.random.default_rng(seed)
    gx, gy = rng.integers(-3, 4, (2, 5 + seed % 3, 3 + seed % 4)).astype(float)
    magnitude = np.hypot(gx, gy)
    height, width = magnitude.shape
    expected = np.zeros_like(magnitude)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            u, v, m = gx[y, x], gy[y, x], magnitude[y, x]
            if m == 0:
                continue
            sx, sy = 1 if u >= 0 else -1, 1 if v >= 0 else -1
            dx, dy = (sx, 0) if abs(u) >= abs(v) else (0, sy)
            weight = min(abs(u), abs(v)) / max(abs(u), abs(v))
            if all(
                m
                >= (1 - weight) * magnitude[y + s * dy, x + s * dx]
                + weight * magnitude[y + s * sy, x + s * sx]
                for s in (1, -1)
            ):
                expected[y, x] = m
    np.testing.assert_array_equal(_suppress(gx, gy), expected)


@pytest.mark.parametrize("offsets", [[(2, 0)], [(-2, 0)], [(0, 2)], [(0, -2)], [(1, 2), (2, 0)]])
def test_convolution_with_a_one_sided_element(offsets):
    f = np.random.default_rng(30).random((6, 7))
    kernel = np.full((5, 5), np.nan)
    for x, y in offsets:
        kernel[2 + y, 2 + x] = 2.0
    padded = np.pad(f, 2, "reflect")
    expected = sum(padded[2 - y : 8 - y, 2 - x : 9 - x] for x, y in offsets) / len(offsets)
    got = linear.Convolution.invoke(_double(f), NonFlatSE(Point(2, 2), kernel.tolist()))
    np.testing.assert_allclose(got.getDoubleArray().reshape(6, 7), expected)


@pytest.mark.parametrize("size", [1, 2])
def test_the_smallest_mean_filter_is_3_by_3(size):
    img = _double(np.random.default_rng(31).random((5, 6)))
    expected = linear.MeanFilter.invoke(img, 3)
    with pytest.warns(UserWarning, match="increased to 3"):
        got = linear.MeanFilter.invoke(img, size)
    np.testing.assert_array_equal(got.getDoubleArray(), expected.getDoubleArray())


def test_a_size_of_3_is_taken_as_it_is():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        linear.MeanFilter.invoke(_double(np.zeros((4, 4))), 3)


def test_the_largest_deviation_of_a_gaussian_filter():
    got = linear.GaussianFilter.invoke(_double(np.full((2, 2), 0.5)), 1000.0)
    np.testing.assert_allclose(got.getDoubleArray(), 0.5)


@pytest.mark.parametrize("kind", ["GX", "GY", "GRAD"])
def test_a_normalized_sobel_gradient_is_stretched(kind):
    img = _bytes(np.random.default_rng(32).integers(60, 100, (5, 6)))
    kind = getattr(linear.Sobel, kind)
    plain = linear.Sobel.invoke(img, kind).getDoubleArray()
    got = linear.Sobel.invoke(img, kind, True)
    stretched = (plain - plain.min()) / np.ptp(plain)
    np.testing.assert_allclose(got.getByteArray(), np.floor(stretched * 255 + 0.5), atol=1)


# ---------------------------------------------------------------------- Hough
@pytest.mark.parametrize("block", [3, 4096])
def test_every_edge_pixel_votes_once_per_angle(monkeypatch, block):
    module = importlib.import_module("morpha.algorithms.hough.HoughTransformLine")
    monkeypatch.setattr(module, "_BLOCK", block)
    values = np.zeros((9, 11), int)
    values[2:7, 3:9] = 200
    img = _bytes(values)
    edges = GExternGradient.invoke(img, FlatSE.square(3)).getByteArray().reshape(9, 11)
    diag = img.getDiagonal()
    expected = np.zeros((2 * diag, 180), int)
    for y, x in zip(*np.nonzero(edges)):
        for degrees in range(180):
            angle = degrees * (math.pi / 180)
            row = math.floor(x * det_cos(angle) + y * det_sin(angle) + 0.5) + diag
            expected[min(max(row, 0), 2 * diag - 1), degrees] += 1
    got = hough.HoughTransformLine.invoke(img).getIntArray().reshape(2 * diag, 180)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("corner", [0, 3])
def test_circle_votes_lie_along_the_gradient(corner):
    values = np.zeros((9, 11), int)
    values[corner : corner + 5, corner : corner + 6] = 200
    img = _bytes(values)
    edges = linear.Sobel.invoke(img, 2, True).getByteArray().reshape(9, 11)
    theta = linear.Sobel.invoke(img, 3, False).getDoubleArray().reshape(9, 11)
    expected = np.zeros((9, 11), int)
    for y, x in zip(*np.nonzero(edges)):
        for r in range(1, img.getDiagonal()):
            for sign in (1, -1):
                a = math.floor(x - sign * r * det_cos(theta[y, x]) + 0.5)
                b = math.floor(y - sign * r * det_sin(theta[y, x]) + 0.5)
                if 0 <= a < 11 and 0 <= b < 9:
                    expected[b, a] += 1
    got = hough.HoughTransformCircle.invoke(img).getByteArray().reshape(9, 11)
    np.testing.assert_array_equal(got, np.minimum(expected, 255))


# ---------------------------------------------------------------------- histograms
@pytest.mark.parametrize("name", ["HSY733Histogram", "HSY744Histogram", "HSY833Histogram"])
def test_a_normalized_histogram_is_of_fractions(name):
    values = np.random.default_rng(33).integers(0, 3, (4, 5, 3))
    operator = getattr(histogram, name)
    counts = operator.invoke(_bytes(values))
    np.testing.assert_allclose(operator.invoke(_bytes(values), True), np.array(counts) / 20)


def test_hues_count_from_the_floor_of_saturation_and_luma():
    hsy = np.array([[[0.0, _FLOOR, 0.5], [0.5, 0.5, _FLOOR], [0.25, 0.5, _FLOOR / 2]]])
    got = histogram.SaturationWeightedHueHistogram.invoke(_double(hsy))
    weights = [1 / (1 + math.exp(-5 * (s - 0.5))) for s in (_FLOOR, 0.5)]
    expected = np.zeros(12)
    expected[[0, 6]] = np.array(weights) / sum(weights)
    np.testing.assert_allclose(got, expected)


def test_a_custom_histogram_needs_a_bin_for_every_value():
    img = _bytes(np.array([[0, 3]]))
    assert histogram.CustomHistogram.invoke(img, False, 4) == [1, 0, 0, 1]
    with pytest.raises(GlobalException, match="3"):
        histogram.CustomHistogram.invoke(img, False, 3)


def test_an_empty_histogram_has_no_picture():
    with pytest.raises(GlobalException):
        histogram.Histogram2Image.invoke([])


def test_only_the_magnitude_is_shifted():
    f = np.random.default_rng(34).random((4, 5))
    real, imaginary, magnitude = DFT2D.invoke(_double(f), True)
    spectrum = np.fft.fft2(f, norm="ortho")
    np.testing.assert_allclose(real.getDoubleArray(), spectrum.real.ravel(), atol=1e-12)
    np.testing.assert_allclose(imaginary.getDoubleArray(), spectrum.imag.ravel(), atol=1e-12)
    np.testing.assert_allclose(
        magnitude.getDoubleArray(), np.fft.fftshift(np.abs(spectrum)).ravel()
    )


# ---------------------------------------------------------------------- noise and files
def test_gaussian_noise_is_added():
    img = _double(np.full((3, 4), 0.5))
    random.seed(5)
    expected = [min(max(0.5 + 0.1 * random.gauss(0, 1), 0), 1) for _ in range(12)]
    random.seed(5)
    np.testing.assert_allclose(noise.Gaussian.invoke(img, 0.1).getDoubleArray(), expected)
    with pytest.raises(GlobalException):
        noise.Gaussian.invoke(img, math.inf)


@pytest.mark.parametrize("width, height", [(1, 3), (3, 1), (1, 1)])
def test_flow_files_one_pixel_wide(tmp_path, width, height):
    path = tmp_path / "a.flo"
    flow = [float(v) for i in range(width * height) for v in (1, i)]
    path.write_bytes(struct.pack(f"<fii{len(flow)}f", 202021.25, width, height, *flow))
    got = io.LoadFLO.invoke(str(path))
    assert (got.getXDim(), got.getYDim()) == (width, height)
    expected = [(math.atan2(i, 1) + math.pi) / math.tau for i in range(width * height)]
    np.testing.assert_allclose(got.getDoubleArray(), expected)


@pytest.mark.parametrize("width, height", [(0, 0), (0, 3), (3, 0), (-1, -1)])
def test_an_empty_flow_file_is_refused(tmp_path, width, height):
    path = tmp_path / "a.flo"
    path.write_bytes(struct.pack("<fii", 202021.25, width, height))
    with pytest.raises(GlobalException, match="dimension|size|positive"):
        io.LoadFLO.invoke(str(path))


def test_raw_files_hold_bytes(tmp_path):
    path = tmp_path / "a.raw"
    path.write_text("0,255\n")
    assert io.LoadRAW.invoke(str(path)).getByteArray().tolist() == [0, 255]
    for text in ["-1,0\n", "0,256\n", "0\n0,1\n", ""]:
        path.write_text(text)
        with pytest.raises(GlobalException):
            io.LoadRAW.invoke(str(path))


@pytest.mark.parametrize(
    "mode, options, channels",
    [("P", {}, 3), ("P", {"transparency": 0}, 4), ("CMYK", {}, 3), ("LA", {}, 2)],
)
def test_other_colour_modes_are_loaded_as_colour(tmp_path, mode, options, channels):
    PILImage = pytest.importorskip("PIL.Image")
    path = tmp_path / ("a.jpg" if mode == "CMYK" else "a.png")
    PILImage.new(mode, (3, 2)).save(path, **options)
    got = io.LoadImage.invoke(str(path))
    assert (got.getXDim(), got.getYDim(), got.getCDim()) == (3, 2, channels)
