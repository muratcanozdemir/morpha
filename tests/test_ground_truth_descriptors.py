"""Colour and texture descriptors recomputed with NumPy, SciPy and scikit-image."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image, doubles, mask_image, pixels

from morpha.algorithms import color as descriptors
from morpha.algorithms import texture
from morpha.algorithms.histogram.Histogram2Image import Histogram2Image
from morpha.util.se.FlatSE import FlatSE

ndi = reference("scipy.ndimage")
morphology = reference("skimage.morphology")

RNG = np.random.default_rng(61)
SQUARE = np.ones((3, 3), dtype=bool)


def close(got, want, atol=1e-9):
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)


def smooth(shape=(24, 27)) -> np.ndarray:
    f = ndi.gaussian_filter(RNG.random(shape), 1.2)
    return (np.round((f - f.min()) / np.ptp(f) * 12) * 20).astype(np.uint8)


def footprint(se: FlatSE) -> np.ndarray:
    offsets = [(p.x, p.y) for p in se.getCoords()]
    r = max(max(abs(x), abs(y)) for x, y in offsets)
    out = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
    for x, y in offsets:
        out[y + r, x + r] = True
    return out


def opening(f, fp):
    eroded = ndi.grey_erosion(f, footprint=fp, mode="constant", cval=255)
    return ndi.grey_dilation(eroded, footprint=fp[::-1, ::-1], mode="constant", cval=0)


def closing(f, fp):
    dilated = ndi.grey_dilation(f, footprint=fp, mode="constant", cval=0)
    return ndi.grey_erosion(dilated, footprint=fp[::-1, ::-1], mode="constant", cval=255)


def disc_opening(f, radius, closed=False):
    """Opening, or closing, by the octagon of ``radius`` alternate crosses and squares."""
    cross = ndi.generate_binary_structure(2, 1)
    steps = [cross if k % 2 == 0 else SQUARE for k in range(radius)]
    first, second = (ndi.grey_erosion, 255), (ndi.grey_dilation, 0)
    if closed:
        first, second = second, first
    for (operator, outside), elements in ((first, steps), (second, steps[::-1])):
        for fp in elements:
            f = operator(f, footprint=fp, mode="constant", cval=outside)
    return f


def magnitude(f, shifted=False):
    spectrum = np.abs(np.fft.fft2(f / 255, norm="ortho"))
    return np.fft.fftshift(spectrum) if shifted else spectrum


def test_border_interior_histograms():
    f = (RNG.integers(0, 3, (12, 15, 3)) * 100).astype(np.uint8)
    index = (f // 64) @ [16, 4, 1]
    cross = ndi.generate_binary_structure(2, 1)
    interior = ndi.maximum_filter(index, footprint=cross, mode="nearest") == ndi.minimum_filter(
        index, footprint=cross, mode="nearest"
    )
    interior[[0, -1]] = interior[:, [0, -1]] = False  # the edge of the image is border
    want = [np.bincount(index[m], minlength=64) / index.size for m in (interior, ~interior)]
    close(descriptors.BIC.invoke(byte_image(f)), np.concatenate(want))


@pytest.mark.parametrize("shape", [(17, 20), (5, 30), (3, 4)])
def test_colour_structure(shape):
    f = (RNG.integers(0, 3, (*shape, 3)) * 100).astype(np.uint8)
    index = (f // 64) @ [16, 4, 1]
    window = (min(8, shape[0]), min(8, shape[1]))
    views = np.lib.stride_tricks.sliding_window_view(index, window)
    want = [(views == c).any(axis=(-1, -2)).mean() for c in range(64)]
    close(descriptors.ColorStructureRGB64.invoke(byte_image(f)), want)


def test_autocorrelogram():
    f = np.stack([RNG.integers(0, 2, (11, 13)) for _ in range(3)], -1).astype(np.uint8)
    index = f @ [9, 3, 1]
    want = []
    for d in (1, 3, 5, 7):
        ring = np.pad(np.zeros((2 * d - 1,) * 2), 1, constant_values=1)
        same = np.zeros(63)
        for colour in np.unique(index):
            member = (index == colour).astype(float)
            neighbours = ndi.correlate(member, ring, mode="constant")
            same[colour] = (neighbours * member).sum() / (8 * d * member.sum())
        want.append(same)
    got = descriptors.AutoCorrelogramHSY733.invoke(byte_image(f))
    close(got, np.concatenate(want))


def test_colour_moments():
    f = RNG.integers(0, 256, (7, 9, 3)).astype(np.uint8)
    y, x = np.mgrid[1:8, 1:10]
    r, g, b = np.moveaxis(f / 255, -1, 0)
    colours = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2)]
    colours += [(1, 1, 0), (1, 0, 1), (0, 1, 1)]
    want = [
        (x**p * y**q * r**i * g**j * b**k).sum() / f[:, :, 0].size
        for p, q in [(0, 0), (0, 1), (1, 0)]
        for i, j, k in colours
    ]
    np.testing.assert_allclose(descriptors.ColorMoments.invoke(byte_image(f)), want)


def test_colour_moment_invariants_ignore_a_scaling_of_each_channel():
    f = RNG.random((13, 14, 3))
    plain = descriptors.ColorMomentInvariants.invoke(double_image(f))
    scaled = descriptors.ColorMomentInvariants.invoke(double_image(f * [0.5, 0.8, 0.3]))
    np.testing.assert_allclose(scaled, plain, rtol=1e-6, atol=1e-9)


def test_histogram_bar_chart():
    histo = RNG.integers(0, 50, 256).astype(float)
    got = pixels(Histogram2Image.invoke(histo.tolist())) > 0
    height = 256 * histo / histo.max()
    rows = np.arange(256)[:, None]
    assert np.array_equal(got, rows >= np.ceil(256 - height))


def test_circular_granulometry_by_radius():
    f = smooth()
    got = texture.CircularGranulometry.invoke(byte_image(f), 3, 2, 0)
    want = [
        disc_opening(f, 2 * i + 1, closed).sum() / f.sum()
        for closed in (False, True)
        for i in range(3)
    ]
    np.testing.assert_allclose(got, want)


def test_circular_granulometry_is_a_granulometry():
    # Each radius removes at least what the one before it removed.
    f = byte_image((RNG.random((31, 33)) < 0.8) * np.uint8(200))
    got = texture.CircularGranulometry.invoke(f, 6, 1, 0)
    assert all(a >= b for a, b in zip(got[:6], got[1:6]))
    assert all(a <= b for a, b in zip(got[6:], got[7:]))


def test_circle_covariance_by_radius():
    f = smooth()
    got = texture.RotationInvariantMorphologicalCovariance.invoke(byte_image(f), 3, 2, 0)
    want = [
        operator(f, footprint(FlatSE.circle(2 * i + 1))).sum() / f.sum()
        for operator in (opening, closing)
        for i in range(3)
    ]
    np.testing.assert_allclose(got, want)


@pytest.mark.parametrize("valuation", ["VARIANCE", "SKEWNESS", "KURTOSIS", "FOURIER_VOLUME"])
def test_granulometry_valuations(valuation):
    stats = reference("scipy.stats")
    code, function = {
        "VARIANCE": (5, np.var),
        "SKEWNESS": (6, lambda g: stats.skew(g.ravel())),
        "KURTOSIS": (7, lambda g: stats.kurtosis(g.ravel(), fisher=False)),
        "FOURIER_VOLUME": (1, lambda g: magnitude(g * 255).sum()),
    }[valuation]
    f = smooth()
    got = texture.CircularGranulometry.invoke(byte_image(f), 2, 1, code)
    want = function(disc_opening(f, 2) / 255) / function(f / 255)
    assert got[1] == pytest.approx(want)


@pytest.mark.parametrize("fourier", [False, True])
def test_point_pair_covariances(fourier):
    f = smooth()
    op = texture.MorphologicalCovarianceFFT if fourier else texture.MorphologicalCovariance
    measure = (lambda g: magnitude(g).sum()) if fourier else np.sum
    got = op.invoke(byte_image(f), 3)
    for direction, (dy, dx) in enumerate([(1, 0), (1, 1), (0, 1), (-1, 1)]):
        for i in range(1, 4):
            pair = np.zeros((2 * i + 1,) * 2, dtype=bool)
            pair[i - i * dy, i - i * dx] = pair[i + i * dy, i + i * dx] = True
            eroded = ndi.grey_erosion(f, footprint=pair, mode="constant", cval=0)
            want = measure(eroded) / measure(f)
            assert got[direction * 3 + i - 1] == pytest.approx(want), (direction, i)


@pytest.mark.parametrize("fourier", [False, True])
def test_multi_circle_spectra(fourier):
    f = smooth((26, 30))
    op, element = (
        (texture.MultiCircleFFTCovariance, FlatSE.circle)
        if fourier
        else (texture.MultiCircleFFTGranulometry, FlatSE.disk)
    )
    y, x = np.mgrid[0:26, 0:30]
    distance = np.hypot(x - 15, y - 13)
    discs = [distance <= (i + 1) * 13 // 3 for i in range(2)] + [distance >= 0]

    def rings(g):
        return np.array([magnitude(g, shifted=True)[d].sum() for d in discs])

    got = op.invoke(byte_image(f), 2, 1, 3)
    want = [
        rings(operator(f, footprint(element(i + 1)))) / rings(f)
        for operator in (opening, closing)
        for i in range(2)
    ]
    close(got, np.concatenate(want))


def test_multi_resolution_histograms():
    f = smooth()
    got = texture.MultiResolutionHistogram.invoke(byte_image(f))
    want = [
        np.bincount(operator(f // 8, footprint(FlatSE.circle(2 * i + 1))).ravel(), minlength=32)
        / f.size
        for operator in (opening, closing)
        for i in range(8)
    ]
    close(got, np.concatenate(want))


@pytest.mark.parametrize("size", [1, 5, 12])
def test_component_area_profile_matches_higra(size):
    hg = reference("higra")
    f = smooth((14, 16))
    graph = hg.get_8_adjacency_graph(f.shape)
    tree, _ = hg.component_tree_max_tree(graph, f)
    area = hg.attribute_area(tree)
    ratio = (area / area[tree.parents()])[tree.num_leaves() :]
    index = np.clip(np.ceil(ratio * size), 1, size).astype(int) - 1
    want = np.bincount(index, minlength=size) / index.size
    close(texture.CCBasedAreaProfile.invoke(byte_image(f), size), want)


def test_orientation_map_is_the_dominant_structure_tensor_direction():
    f = ndi.gaussian_filter(RNG.random((19, 23)), 1.0)
    dx, dy = np.zeros_like(f), np.zeros_like(f)
    dx[1:-1, 1:-1] = f[1:-1, :-2] - f[1:-1, 2:]
    dy[1:-1, 1:-1] = f[:-2, 1:-1] - f[2:, 1:-1]
    window = np.ones((5, 5))
    jxx = ndi.correlate(dx * dx - dy * dy, window, mode="constant")
    jxy = ndi.correlate(2 * dx * dy, window, mode="constant")
    want = (np.arctan2(jxy, jxx) + np.pi) / (2 * np.pi)
    got = doubles(texture.OrientationMap.invoke(double_image(f), 5))
    turn = np.angle(np.exp(2j * np.pi * (got - want)))[1:-1, 1:-1]
    close(turn, 0)
    counts = np.histogram(got, bins=8, range=(0, 1))[0]
    close(texture.OrientationHistogram.invoke(double_image(f), 8, 5), counts / f.size)


def test_multi_texton_histogram_of_a_flat_image_has_one_texton_and_one_orientation():
    # Nothing distinguishes one place from another, so only one bin of each kind fills.
    f = np.full((12, 12, 3), 200, dtype=np.uint8)
    got = np.array(texture.MultiTextonHistogram.invoke(byte_image(f)))
    assert np.count_nonzero(got[:64]) == 1
    assert np.count_nonzero(got[64:]) == 1


def test_line_granulometry_of_a_mask():
    f = ndi.binary_opening(RNG.random((20, 24)) < 0.7)
    got = texture.LineGranulometry.invoke(mask_image(f), 2, 0)
    for i in (1, 2):
        line = np.ones((1, 2 * i + 1), dtype=bool)
        want = morphology.dilation(morphology.erosion(f, line, mode="ignore"), line, mode="ignore")
        assert got[i - 1] == pytest.approx(want.sum() / f.sum())


@pytest.mark.parametrize(
    "op", [texture.SpatialCircularGranulometry, texture.SpatialCircularGranulometryFFT]
)
def test_spatial_granulometries_are_normalised_moments(op):
    measure = reference("skimage.measure")
    f = smooth()

    def nu(g):
        if op is texture.SpatialCircularGranulometryFFT:
            g = magnitude(g)
        else:
            g = g / 255
        central = measure.moments_central(g.astype(float), order=2)
        return measure.moments_normalized(central, order=2)[0, 2]

    got = op.invoke(byte_image(f), 2, 1, 2, 0)
    want = [nu(disc_opening(f, i, closed)) / nu(f) for closed in (False, True) for i in (1, 2)]
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_attribute_profile_by_area():
    from morpha.algorithms.mm.gray.connected.attribute.Area import Area

    f = smooth()
    got = texture.AttributeProfile.invoke(byte_image(f), [Area(4), Area(15)], 0)
    want = [
        operator(f, area, connectivity=2).sum() / f.sum()
        for operator in (morphology.area_opening, morphology.area_closing)
        for area in (4, 15)
    ]
    close(got, want)
