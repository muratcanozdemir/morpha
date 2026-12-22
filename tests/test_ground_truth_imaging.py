"""Filtering, resampling, colour, segmentation and line art compared with SciPy,
scikit-image and scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image, doubles, pixels, same_partition

from morpha.algorithms import conversion
from morpha.algorithms.geometric.Resample import Resample
from morpha.algorithms.geometric.Rotation import Rotation
from morpha.algorithms.geometric.ToPolar import ToPolar
from morpha.algorithms.linear.Gabor import Gabor
from morpha.algorithms.linear.Prewitt import Prewitt
from morpha.algorithms.segmentation.HysteresisThreshold import HysteresisThreshold
from morpha.algorithms.segmentation.MeanShift import MeanShift
from morpha.algorithms.shape.DominantPointsDetection import DominantPointsDetection

ndi = reference("scipy.ndimage")
color = reference("skimage.color")
filters = reference("skimage.filters")
measure = reference("skimage.measure")

RNG = np.random.default_rng(31)
F = RNG.random((13, 17))


def close(got, want, atol=1e-12):
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)


def stretched(a: np.ndarray) -> np.ndarray:
    return (a - a.min()) / (a.max() - a.min())


@pytest.mark.parametrize("kind", [Prewitt.GX, Prewitt.GY, Prewitt.GRAD])
def test_prewitt(kind):
    gx, gy = ndi.prewitt(F, 1, mode="mirror"), ndi.prewitt(F, 0, mode="mirror")
    want = [gx, gy, np.hypot(gx, gy)][kind]
    close(doubles(Prewitt.invoke(double_image(F), kind)), stretched(want), 1e-9)


def test_gabor_kernel_and_response():
    wavelength, angle, aspect, bandwidth = 4.0, 0.6, 0.5, 1.0
    algorithm = Gabor()
    algorithm.waveLength, algorithm.orientations, algorithm.phaseOffset = wavelength, [angle], 0.3
    algorithm.aspectRatio, algorithm.bandwidth = aspect, bandwidth
    algorithm.width, algorithm.height = 7, 5
    kernel = algorithm.getKernel()
    got = np.array([[kernel.getXYDouble(x, y) for x in range(7)] for y in range(5)])

    sigma_x = wavelength / np.pi * np.sqrt(np.log(2) / 2) * (2**bandwidth + 1) / (2**bandwidth - 1)
    # scikit-image's kernel carries the Gaussian's normalisation and has its own support.
    theirs = filters.gabor_kernel(
        1 / wavelength, theta=angle, sigma_x=sigma_x, sigma_y=sigma_x / aspect, offset=0.3
    ).real
    cy, cx = theirs.shape[0] // 2, theirs.shape[1] // 2
    theirs = theirs[cy - 2 : cy + 3, cx - 3 : cx + 4] * 2 * np.pi * sigma_x**2 / aspect
    close(got, theirs - theirs.mean())

    response = ndi.convolve(F, got, mode="mirror")
    if abs(got.sum()) > 1e-8:
        response /= got.sum()
    result = Gabor.invoke(double_image(F), wavelength, [angle], 0.3, aspect, bandwidth, 7, 5)
    close(doubles(result), stretched(response), 1e-9)


@pytest.mark.parametrize("ratios", [(2.0, 2.0), (0.5, 0.7), (1.7, 1.3)])
@pytest.mark.parametrize("method,order", [(Resample.NEAREST_NEIGHBOR, 0), (Resample.BILINEAR, 1)])
def test_resampling_samples_at_scaled_coordinates(ratios, method, order):
    ratio_x, ratio_y = ratios
    f = F * 6 - 3  # values need not lie in [0, 1]
    got = Resample.invoke(double_image(f), ratio_x, ratio_y, method)
    y, x = np.mgrid[0 : got.getYDim(), 0 : got.getXDim()]
    coordinates = np.array([y / ratio_y, x / ratio_x])
    if order == 0:
        coordinates = np.floor(coordinates)
    want = ndi.map_coordinates(f, coordinates, order=order, mode="nearest")
    close(doubles(got), want)


def test_bicubic_resampling_interpolates_cubics_exactly():
    y, x = np.mgrid[0:9, 0:11].astype(float)

    def cubic(x, y):
        return (x - 4) ** 3 / 300 + (y - 3) ** 2 / 50 - x * y / 200

    got = doubles(Resample.invoke(double_image(cubic(x, y)), 4.0, 4.0, Resample.BICUBIC))
    v, u = np.mgrid[0:36, 0:44] / 4
    inside = (u >= 1) & (u <= 8) & (v >= 1) & (v <= 6)
    close(got[inside], cubic(u, v)[inside], 1e-9)


@pytest.mark.parametrize("shape", [(21, 21), (30, 17), (64, 48)])
def test_polar_resampling_takes_the_nearest_pixel(shape):
    f = RNG.random(shape)
    got = doubles(ToPolar.invoke(double_image(f)))
    radius, degrees = np.mgrid[0 : got.shape[0], 0:360]
    theta = np.radians(degrees)
    y = radius * np.sin(theta) + shape[0] // 2
    x = radius * np.cos(theta) + shape[1] // 2
    # Snap rounding noise, so that a right angle stays on its row or column.
    y, x = np.round(y, 9), np.round(x, 9)
    y, x = np.floor(y + 0.5), np.floor(x + 0.5)
    close(got, ndi.map_coordinates(f, [y, x], order=0, mode="nearest"))


@pytest.mark.parametrize("angle", [17.0, 45.0, 200.0])
def test_bilinear_rotation(angle):
    f = F
    got = doubles(Rotation.invoke(double_image(f), angle, Rotation.BILINEAR))
    theta = np.radians(angle)
    y, x = np.mgrid[0 : got.shape[0], 0 : got.shape[1]].astype(float)
    x, y = x - (got.shape[1] - 1) / 2, y - (got.shape[0] - 1) / 2
    sx = x * np.cos(theta) + y * np.sin(theta) + (f.shape[1] - 1) / 2
    sy = -x * np.sin(theta) + y * np.cos(theta) + (f.shape[0] - 1) / 2
    inside = (sx > 0) & (sx < f.shape[1] - 1) & (sy > 0) & (sy < f.shape[0] - 1)
    close(got[inside], ndi.map_coordinates(f, [sy, sx], order=1)[inside], 1e-9)


def test_lab_and_xyz_conversions():
    lab = color.rgb2lab(RNG.random((9, 10, 3)))
    got = doubles(conversion.LAB2XYZ.invoke(double_image(lab)))
    close(got, color.lab2xyz(lab), 2e-4)


@pytest.mark.parametrize("low,high", [(0.3, 0.8), (100 / 255, 200 / 255), (7 / 255, 9 / 255)])
def test_hysteresis_includes_the_thresholds(low, high):
    levels = RNG.integers(0, 256, (30, 30)).astype(np.uint8)
    if high < 0.1:
        levels %= 12
    weak = levels >= round(low * 255, 9)
    strong = levels >= round(high * 255, 9)
    want = ndi.label(weak, np.ones((3, 3)))[0]
    want = np.isin(want, want[strong]) & weak
    got = doubles(HysteresisThreshold.invoke(byte_image(levels), low, high)) > 0
    assert np.array_equal(got, want)


def test_hysteresis_at_every_byte_level():
    levels = np.arange(256, dtype=np.uint8)[None, :]
    for k in range(1, 255):
        got = doubles(HysteresisThreshold.invoke(byte_image(levels), k / 255, (k + 1) / 255))
        assert np.flatnonzero(got[0])[0] == k, k


def test_mean_shift_separates_colour_clusters_like_scikit_learn():
    cluster = reference("sklearn.cluster")
    centres = np.array([[30, 40, 50], [200, 60, 60], [90, 210, 120]])
    which = RNG.integers(0, 3, (12, 14))
    f = (centres[which] + RNG.integers(-6, 7, (12, 14, 3))).astype(np.uint8)
    # A spatial window over the whole image leaves only the colours to cluster.
    got = pixels(MeanShift.invoke(byte_image(f), 100.0, 25.0))
    lab = color.rgb2luv(f).reshape(-1, 3)
    labels = cluster.MeanShift(bandwidth=25.0).fit_predict(lab)
    ours = np.unique(got.reshape(-1, 3), axis=0, return_inverse=True)[1]
    assert same_partition(ours.reshape(-1), labels)
    for label in np.unique(labels):
        member = labels.reshape(12, 14) == label
        assert np.abs(got[member][0] - f[member].mean(axis=0)).max() <= 0.5


def test_dominant_points_are_a_douglas_peucker_simplification():
    f = np.zeros((60, 70), dtype=np.uint8)
    f[5:25, 8:60] = f[20:50, 30:45] = 255
    got = DominantPointsDetection.invoke(byte_image(f), 2.0)
    corners = {(p.x, p.y) for p in got}
    (outline,) = measure.find_contours(np.pad(f, 1) / 255, 0.5, fully_connected="high")
    simplified = measure.approximate_polygon(outline, 2.0) - 1
    # The two trace the boundary half a pixel apart, so compare corners, not coordinates.
    for y, x in simplified:
        assert min(np.hypot(x - u, y - v) for u, v in corners) <= 2.5, (x, y)
    for u, v in corners:
        assert min(np.hypot(x - u, y - v) for y, x in simplified) <= 2.5, (u, v)


def test_resample_size_is_not_lost_to_rounding_noise():
    image = double_image(RNG.random((100, 100)))
    out = Resample.invoke(image, 0.29, 0.57, Resample.NEAREST_NEIGHBOR)
    assert (out.getXDim(), out.getYDim()) == (29, 57)
