"""Pointwise operators, transforms, histograms and statistics compared with NumPy, the
standard library and Pillow."""

from __future__ import annotations

import colorsys
import struct

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image, doubles, ints, mask_image, pixels

from morpha import Point
from morpha.algorithms import arithmetic, conversion, histogram
from morpha.algorithms.frequential.DFT2D import DFT2D
from morpha.algorithms.frequential.FFT import FFT
from morpha.algorithms.frequential.IDFT2D import IDFT2D
from morpha.algorithms.frequential.IFFT import IFFT
from morpha.algorithms.geometric.Crop import Crop
from morpha.algorithms.io import LoadFLO, LoadImage, SaveImage
from morpha.algorithms.logical.Quantization import Quantization
from morpha.algorithms.point.Inversion import Inversion
from morpha.algorithms.point.Log import Log
from morpha.algorithms.point.Power import Power
from morpha.algorithms.segmentation.LabelsToMeanHue import LabelsToMeanHue
from morpha.algorithms.segmentation.LabelsToMeanValue import LabelsToMeanValue
from morpha.algorithms.statistical.ContrastRatio import ContrastRatio
from morpha.algorithms.statistical.NMSE import NMSE
from morpha.algorithms.statistical.Normalize import Normalize
from morpha.algorithms.statistical.PCA import PCA
from morpha.algorithms.statistical.ReversePCA import ReversePCA
from morpha.IntegerImage import IntegerImage
from morpha.util.ordering import Lexico

RNG = np.random.default_rng(23)
A, B = RNG.random((9, 13)), RNG.random((9, 13))
RGB = RNG.integers(0, 256, (11, 14, 3)).astype(np.uint8)


def close(got, want, atol=1e-12):
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)


def label_image(values: np.ndarray) -> IntegerImage:
    image = IntegerImage(values.shape[1], values.shape[0], 1)
    image.setIntArray(values.reshape(-1))
    return image


@pytest.mark.parametrize(
    "op,function",
    [
        (arithmetic.Addition, lambda a, b: np.clip(a + b, 0, 1)),
        (arithmetic.Subtraction, lambda a, b: np.clip(a - b, 0, 1)),
        (arithmetic.Multiplication, lambda a, b: np.clip(a * b, 0, 1)),
        (arithmetic.AbsSubtraction, lambda a, b: np.abs(a - b)),
        (arithmetic.Average, lambda a, b: (a + b) / 2),
        (arithmetic.Maximum, np.maximum),
        (arithmetic.Minimum, np.minimum),
    ],
)
def test_binary_arithmetic(op, function):
    close(doubles(op.invoke(double_image(A), double_image(B))), function(A, B))


def test_unary_arithmetic_and_point_operators():
    image = double_image(A)
    close(doubles(arithmetic.Absolute.invoke(double_image(A - 0.5))), np.abs(A - 0.5))
    close(doubles(arithmetic.AdditionC.invoke(image, 0.3)), np.clip(A + 0.3, 0, 1))
    close(doubles(arithmetic.SubtractionC.invoke(image, 0.3)), np.clip(A - 0.3, 0, 1))
    close(doubles(Inversion.invoke(image)), 1 - A)
    close(doubles(Log.invoke(image)), np.log10(1 + A))
    close(doubles(Power.invoke(image, 2.2)), np.power(A, 2.2))
    assert arithmetic.Equal.invoke(image, double_image(A))
    assert not arithmetic.Equal.invoke(image, double_image(B))


def test_vectorial_extrema_of_a_lexicographic_order():
    a, b = RNG.integers(0, 3, (2, 6, 7, 3)).astype(np.uint8)
    # Python compares tuples lexicographically.
    pairs = list(zip(map(tuple, a.reshape(-1, 3)), map(tuple, b.reshape(-1, 3))))
    for op, pick in [(arithmetic.VectorialMaximum, max), (arithmetic.VectorialMinimum, min)]:
        got = pixels(op.invoke(byte_image(a), byte_image(b), Lexico()))
        assert np.array_equal(got, np.array([pick(p, q) for p, q in pairs]).reshape(6, 7, 3))


@pytest.mark.parametrize("bit", [1, 3, 8])
def test_quantization_keeps_the_top_bits(bit):
    f = RNG.integers(0, 256, (7, 8)).astype(np.uint8)
    step = 1 << (8 - bit)
    assert np.array_equal(pixels(Quantization.invoke(byte_image(f), bit)), f // step * step)


@pytest.mark.parametrize("shape", [(8, 12), (7, 9), (1, 5)])
def test_fourier_transforms(shape):
    f = RNG.random(shape)
    image = double_image(f)
    want = np.fft.fft2(f, norm="ortho")
    for shifted in (False, True):
        spectrum = np.fft.fftshift(want) if shifted else want
        real, imag = FFT.invoke(image, shifted, 1)
        close(doubles(real).reshape(shape), spectrum.real)
        close(doubles(imag).reshape(shape), spectrum.imag)
        magnitude, phase = FFT.invoke(image, shifted, 3)
        close(doubles(magnitude).reshape(shape), np.abs(spectrum))
        turn = doubles(phase).reshape(shape) - np.angle(spectrum)
        significant = np.abs(spectrum) > 1e-9
        close(np.angle(np.exp(1j * turn))[significant], 0, 1e-9)
    real, imag, magnitude = DFT2D.invoke(image, False)
    close(doubles(magnitude).reshape(shape), np.abs(want))
    for inverse in (IDFT2D, IFFT):
        close(doubles(inverse.invoke(real, imag)).reshape(shape), f)


def test_crop_is_a_slice():
    f = RNG.integers(0, 256, (10, 12)).astype(np.uint8)
    got = Crop.invoke(byte_image(f), Point(9, 8), Point(2, 1))
    assert np.array_equal(pixels(got), f[1:8, 2:9])


@pytest.mark.parametrize(
    "op,bins",
    [
        (histogram.RGB27Histogram, (3, 3, 3)),
        (histogram.RGB64Histogram, (4, 4, 4)),
    ],
)
def test_joint_rgb_histograms(op, bins):
    width = 86 if bins[0] == 3 else 64
    edges = [width * np.arange(n + 1) for n in bins]
    want, _ = np.histogramdd(RGB.reshape(-1, 3), bins=edges)
    close(op.invoke(byte_image(RGB), False), want.ravel())
    close(op.invoke(byte_image(RGB), True), want.ravel() / want.sum())


@pytest.mark.parametrize(
    "op,levels,size",
    [
        (histogram.HSY733Histogram, (7, 3, 3), 63),
        (histogram.HSY744Histogram, (7, 4, 4), 112),
        (histogram.HSY833Histogram, (8, 3, 3), 72),
    ],
)
def test_joint_hsy_histograms(op, levels, size):
    f = np.stack([RNG.integers(0, n, (9, 10)) for n in levels], axis=-1).astype(np.uint8)
    index = np.ravel_multi_index(tuple(f.reshape(-1, 3).T), levels)
    stride = 16 if levels[1] == 4 else 9
    hue, rest = np.divmod(index, levels[1] * levels[2])
    want = np.bincount(hue * stride + rest, minlength=size)
    close(op.invoke(byte_image(f), False), want)


def test_custom_histogram():
    f = RNG.integers(0, 20, (9, 10, 2)).astype(np.uint8)
    want = [np.histogram(f[:, :, c], bins=20, range=(0, 20))[0] for c in range(2)]
    got = histogram.CustomHistogram.invoke(byte_image(f), False, 20)
    close(got, np.concatenate(want))


def test_saturation_weighted_hue_histogram():
    f = RNG.random((8, 9, 3))
    hue, saturation, luminance = f.reshape(-1, 3).T
    keep = (saturation >= 12 / 255) & (luminance >= 12 / 255)
    weights = 1 / (1 + np.exp(-5 * (saturation - 0.5)))
    want, _ = np.histogram(hue[keep], bins=12, range=(0, 1), weights=weights[keep])
    got = histogram.SaturationWeightedHueHistogram.invoke(double_image(f))
    close(got, want / weights[keep].sum())


def test_hsy_hue_saturation_and_luma():
    f = RNG.random((8, 9, 3))
    r, g, b = np.moveaxis(f, -1, 0)
    hue, saturation, luma = np.moveaxis(doubles(conversion.RGB2HSY.invoke(double_image(f))), -1, 0)
    # The hue is the angle of the colour in the chromaticity plane.
    angle = np.arctan2(np.sqrt(3) / 2 * (g - b), r - (g + b) / 2)
    close(hue, angle / (2 * np.pi) % 1, 1e-9)
    close(saturation, f.max(axis=-1) - f.min(axis=-1))
    # colorsys rounds the NTSC luma weights to two places.
    ntsc = np.array([colorsys.rgb_to_yiq(*pixel)[0] for pixel in f.reshape(-1, 3)])
    close(luma.ravel(), ntsc, 0.02)
    close(luma, f @ [0.299, 0.587, 0.114])
    back = pixels(conversion.HSY2RGB.invoke(double_image(np.stack([hue, saturation, luma], -1))))
    assert np.abs(back.astype(int) - np.round(f * 255)).max() <= 1


def test_gray_conversions():
    f = RGB / 255
    close(doubles(conversion.RGB2Gray.invoke(byte_image(RGB))), f @ [0.299, 0.587, 0.114])
    close(doubles(conversion.RGB2AVG.invoke(byte_image(RGB))), f.mean(axis=-1))
    total = f.sum(axis=-1, keepdims=True)
    chromaticity = np.divide(f, total, out=np.zeros_like(f), where=total > 0)
    close(doubles(conversion.RGB2cRGB.invoke(byte_image(RGB))), chromaticity)
    assert np.array_equal(pixels(conversion.RGB2RGB64.invoke(byte_image(RGB))), RGB // 64 * 64)


@pytest.mark.parametrize(
    "op,hue_edges,width",
    [
        (conversion.NonUniformHSY733, (22, 45, 70, 155, 186, 278, 330), 86),
        (conversion.NonUniformHSY744, (22, 45, 70, 155, 186, 278, 330), 64),
        (conversion.NonUniformHSY833, (22, 45, 70, 110, 155, 186, 278, 330), 86),
    ],
)
def test_non_uniform_hsy_quantisation(op, hue_edges, width):
    hsy = np.stack(np.meshgrid(np.arange(256), [0, 100, 255]), axis=-1)
    hsy = np.concatenate([hsy, hsy[..., 1:]], axis=-1).astype(np.uint8)
    degrees = np.floor(hsy[..., 0] * (360 / 255))
    # A hue on an edge belongs to the sector below it; the reds wrap around.
    sector = np.digitize(degrees, hue_edges, right=True)
    sector[(sector == len(hue_edges)) | (degrees >= hue_edges[-1])] = 0
    want = np.stack([sector, hsy[..., 1] // width, hsy[..., 2] // width], axis=-1)
    assert np.array_equal(pixels(op.invoke(byte_image(hsy))), want)


def test_circular_distances():
    hue = RNG.random((7, 8))
    for reference_hue in (0.02, 0.5, 0.97):
        turn = np.angle(np.exp(2j * np.pi * (hue - reference_hue))) / (2 * np.pi)
        got = doubles(conversion.Hue2Distance.invoke(double_image(hue), reference_hue))
        close(got, 2 * np.abs(turn))


def test_colour_distance():
    f = RGB / 255
    want = np.linalg.norm(f - [0.2, 0.4, 0.6], axis=-1) / np.sqrt(3)
    got = conversion.EuclideanDistanceFromRGBColor.invoke(byte_image(RGB), 0.2, 0.4, 0.6, False)
    close(doubles(got), want)


def test_mean_hue_and_value_per_region():
    stats = reference("scipy.stats")
    ndi = reference("scipy.ndimage")
    labels = RNG.integers(0, 4, A.shape) * 7
    index = np.unique(labels)
    got = doubles(LabelsToMeanHue.invoke(label_image(labels), double_image(A)))
    for label in index:
        want = stats.circmean(A[labels == label], high=1, low=0)
        close(np.angle(np.exp(2j * np.pi * (got[labels == label] - want))), 0, 1e-9)
    got = doubles(LabelsToMeanValue.invoke(label_image(labels), double_image(A)))
    for label, mean in zip(index, ndi.mean(A, labels, index)):
        close(got[labels == label], mean)


def test_comparison_measures():
    metrics = reference("skimage.metrics")
    image, other = double_image(A), double_image(B)
    error = metrics.normalized_root_mse(A, B, normalization="euclidean")
    assert NMSE.invoke(image, other) == pytest.approx(error**2)
    mask = A > 0.3
    assert ContrastRatio.invoke(image) == pytest.approx(np.ptp(A))
    assert ContrastRatio.invoke(image, mask_image(mask)) == pytest.approx(np.ptp(A[mask]))
    close(doubles(Normalize.invoke(image, 2.0, 3.0)), (A - A.mean()) / A.std() * 3 + 2)


def test_principal_components_match_scikit_learn():
    decomposition = reference("sklearn.decomposition")
    f = RNG.random((8, 9, 3)) @ np.array([[2.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 0.2]])
    model = decomposition.PCA(svd_solver="full").fit(f.reshape(-1, 3))
    algorithm = PCA()
    scores = algorithm.preprocess(double_image(f))
    vectors = np.array(algorithm.eigenvectors)
    values, mean = algorithm.eigenvalues, algorithm.mean
    close(values, model.explained_variance_)
    close(mean, model.mean_)
    signs = np.sign((vectors.T * model.components_).sum(axis=1))
    close(vectors, (model.components_ * signs[:, None]).T, 1e-9)
    close(doubles(scores).reshape(-1, 3), model.transform(f.reshape(-1, 3)) * signs, 1e-9)
    back = ReversePCA.invoke(scores, algorithm.eigenvectors, algorithm.mean)
    close(doubles(back), f, 1e-9)


@pytest.mark.parametrize(
    "array,suffix",
    [
        (RGB, ".png"),
        (RGB[:, :, 0], ".png"),
        (RGB[:, :, 0], ".bmp"),
        (np.arange(30, dtype=np.int32).reshape(5, 6) * 2000, ".png"),
        (np.arange(30, dtype=np.int32).reshape(5, 6) - 70000, ".tif"),
        (A.astype(np.float32).astype(np.float64), ".tif"),
    ],
)
def test_image_files_round_trip_with_pillow(tmp_path, array, suffix):
    pil = reference("PIL.Image")
    path = str(tmp_path / f"saved{suffix}")
    image = label_image(array) if array.dtype == np.int32 else None
    if image is None:
        image = byte_image(array) if array.dtype == np.uint8 else double_image(array)
    SaveImage.invoke(image, path)
    with pil.open(path) as file:
        np.testing.assert_array_equal(np.asarray(file).astype(array.dtype), array)
    labels = array.dtype == np.int32
    loaded = LoadImage.invoke(path, labels=labels)
    np.testing.assert_array_equal(ints(loaded) if labels else loaded.to_numpy(), array)


def test_optical_flow_direction(tmp_path):
    flow = RNG.standard_normal((4, 6, 2)).astype(np.float32)
    path = tmp_path / "flow.flo"
    path.write_bytes(struct.pack("<fii", 202021.25, 6, 4) + flow.astype("<f4").tobytes())
    u, v = np.moveaxis(flow.astype(np.float64), -1, 0)
    close(doubles(LoadFLO.invoke(str(path))), (np.arctan2(v, u) + np.pi) / (2 * np.pi))
