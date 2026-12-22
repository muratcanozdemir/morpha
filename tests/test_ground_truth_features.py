"""Shape, leaf, texture and saliency features, compared with NumPy, SciPy and scikit-image."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _ground_truth import reference
from _images import (
    bools,
    byte_image,
    double_image,
    doubles,
    ints,
    mask_image,
    pixels,
    same_partition,
)

from morpha.algorithms.conversion.RGB2NUHSY733 import RGB2NUHSY733
from morpha.algorithms.conversion.RGB2XYZ import RGB2XYZ
from morpha.algorithms.conversion.XYZ2LAB import XYZ2LAB
from morpha.algorithms.features.QFZBasedStableRegions import QFZBasedStableRegions
from morpha.algorithms.flatzones.angular import LabelBasedAngularQFZ
from morpha.algorithms.flatzones.color import ColorQFZRGBMarginal
from morpha.algorithms.flatzones.gray import GrayQFZ
from morpha.algorithms.hierarchy import OmegaTree
from morpha.algorithms.plants import (
    Angles,
    DominantPointsCharacterization,
    PetioleRemoval,
    VeinProfile,
)
from morpha.algorithms.saliency.SaliencyMap import SaliencyMap
from morpha.algorithms.segmentation.MergeSingletons import MergeSingletons
from morpha.algorithms.segmentation.Seg2Image import Seg2Image
from morpha.algorithms.shape.AngleCodeHistogram import AngleCodeHistogram
from morpha.algorithms.shape.DFTZernikeMoments import DFTZernikeMoments
from morpha.algorithms.shape.DominantPointsDetection import DominantPointsDetection
from morpha.algorithms.shape.EdgeBackForeRatioHistogram import EdgeBackForeRatioHistogram
from morpha.algorithms.shape.FPFT import FPFT
from morpha.algorithms.shape.RegionalMomentsOfInertia import RegionalMomentsOfInertia
from morpha.algorithms.shape.ZernikeMoments import ORDERS, ZernikeMoments
from morpha.algorithms.texture.ExtendedMorphologicalCovariance import (
    ExtendedMorphologicalCovariance,
)
from morpha.algorithms.texture.OrderedAngularVolumesHistogram import (
    OrderedAngularVolumesHistogram,
)
from morpha.algorithms.texture.RotationInvariantGaborFeatures import RotationInvariantGaborFeatures
from morpha.algorithms.texture.SpatialMorphologicalCovarianceFFT import (
    SpatialMorphologicalCovarianceFFT,
)
from morpha.algorithms.mm.binary.path.BPathOpening import BPathOpening
from morpha.util.se.FlatSE import FlatSE
from morpha import IntegerImage

ndi = reference("scipy.ndimage")
sparse = reference("scipy.sparse")
csgraph = reference("scipy.sparse.csgraph")
special = reference("scipy.special")
distance = reference("scipy.spatial.distance")
measure = reference("skimage.measure")
morphology = reference("skimage.morphology")

RNG = np.random.default_rng(83)
SQUARE = np.ones((3, 3), dtype=bool)
CORNER = -90


def smooth(shape=(18, 21), levels=12, sigma=1.2) -> np.ndarray:
    f = ndi.gaussian_filter(RNG.random(shape), sigma)
    return (np.round((f - f.min()) / np.ptp(f) * levels) * (240 // levels)).astype(np.uint8)


def constrained_zones(f: np.ndarray, alpha: int, omega: int) -> np.ndarray:
    """Soille's (alpha, omega) components: each pixel takes its component at the largest
    tolerance up to ``alpha`` whose values span at most ``omega``."""
    index = np.arange(f.size).reshape(f.shape)
    edges = []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        y, x = np.indices(f.shape)
        keep = (y + dy < f.shape[0]) & (x + dx >= 0) & (x + dx < f.shape[1])
        edges.append((index[keep], index[y[keep] + dy, x[keep] + dx]))
    a, b = (np.concatenate(side) for side in zip(*edges))
    values = f.ravel().astype(int)
    result = np.full(f.size, -1)
    count = 0
    for tolerance in range(alpha, -1, -1):
        near = np.abs(values[a] - values[b]) <= tolerance
        graph = sparse.coo_matrix((np.ones(near.sum()), (a[near], b[near])), (f.size, f.size))
        n, labels = csgraph.connected_components(graph, directed=False)
        for label in range(n):
            members = labels == label
            if result[members][0] < 0 and np.ptp(values[members]) <= omega:
                result[members] = count
                count += 1
    return result.reshape(f.shape)


@pytest.mark.parametrize("alpha,omega", [(20, 40), (60, 60), (100, 30)])
def test_quasi_flat_zones_of_hue_distance_and_omega_tree(alpha, omega):
    hue = RNG.random((9, 11))
    turn = np.abs(hue - 0.3)
    near = double_image(2 * np.minimum(turn, 1 - turn))
    got = LabelBasedAngularQFZ.invoke(double_image(hue), alpha, omega, 0.3)
    assert same_partition(ints(got), constrained_zones(pixels(near), alpha, omega))

    f = smooth((9, 11))
    cut = OmegaTree.invoke(byte_image(f)).cut(omega)
    assert same_partition(ints(cut), constrained_zones(f, omega, omega))


def test_stable_regions_are_large_areas_that_persist_over_scales():
    f = smooth((24, 30), levels=4, sigma=4)
    scales = [constrained_zones(f, 10 * i, 10 * i) for i in range(1, 16)]
    areas = np.array([np.bincount(z.ravel())[z] for z in scales])
    runs = np.zeros(areas.shape, dtype=int)
    for s in range(15):
        alive = np.ones(f.shape, dtype=bool)
        for t in range(s, -1, -1):
            alive &= np.abs(areas[s] - areas[t]) < 0.2 * areas[s]
            runs[s] += alive
    want = np.zeros(f.shape, dtype=bool)
    best = runs.argmax(axis=0)
    for y, x in np.ndindex(f.shape):
        s = best[y, x]
        if runs[s, y, x] >= 9 and areas[s, y, x] >= 250:
            want |= scales[s] == scales[s][y, x]
    assert want.any()
    assert np.array_equal(bools(QFZBasedStableRegions.invoke(byte_image(f))), want)


def test_non_uniform_hsy_from_rgb():
    rgb = RNG.integers(0, 256, (8, 9, 3)).astype(np.uint8)
    r, g, b = np.moveaxis(rgb / 255.0, 2, 0)
    angle = np.angle((r - 0.5 * g - 0.5 * b) + 1j * math.sqrt(3) / 2 * (g - b))
    degrees = np.floor(np.mod(angle / (2 * np.pi), 1.0) * 360)
    hue = np.searchsorted([22, 45, 70, 155, 186, 278], degrees)
    hue[degrees >= 330] = 0
    saturation = np.floor(255 * np.ptp(rgb / 255.0, axis=2) / 86)
    luma = np.floor(255 * (0.299 * r + 0.587 * g + 0.114 * b) / 86)
    got = pixels(RGB2NUHSY733.invoke(byte_image(rgb)))
    assert np.array_equal(got, np.stack([hue, saturation, luma], axis=2))


def leaf(height=90, width=80, top=8, left=18) -> tuple[np.ndarray, np.ndarray]:
    """A blade, and the blade with a thin stalk below it."""
    blade = np.zeros((height, width), dtype=bool)
    rows, cols = np.indices(blade.shape)
    blade[((rows - top - 22) / 22.0) ** 2 + ((cols - left - 21) / 20.0) ** 2 <= 1] = True
    whole = blade.copy()
    whole[top + 40 : top + 75, left + 20 : left + 23] = True
    return blade, whole


@pytest.mark.parametrize("top,height", [(8, 90), (408, 560)])
def test_the_stalk_is_removed_at_any_image_size(top, height):
    blade, whole = leaf(height=height, top=top)
    got = bools(PetioleRemoval.invoke(mask_image(whole)))
    # The top-hat takes the narrow end of the blade with the stalk, and no more.
    assert np.array_equal(got[: top + 30], blade[: top + 30])
    assert not got[top + 46 :].any()


def test_leaf_angles_join_its_extreme_points():
    _, whole = leaf()
    image = mask_image(whole)
    trimmed = bools(PetioleRemoval.invoke(image))
    rows, cols = np.nonzero(trimmed)
    stalk_rows, stalk_cols = np.nonzero(whole & ~trimmed)
    stalk = np.array([stalk_cols[0], stalk_rows[0]])
    tip = np.array([cols[0], rows[0]])
    left = np.array([cols.min(), rows[cols == cols.min()][0]])
    right = np.array([cols.max(), rows[cols == cols.max()][0]])

    def angle(a, b, c):
        u, v = a - b, c - b
        return math.floor(abs(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v))) + 0.5)

    want = [
        angle(left, tip, right),
        angle(stalk, left, tip),
        angle(right, stalk, left),
        angle(tip, right, stalk),
        (stalk[1] - tip[1]) / (right[0] - left[0]),
    ]
    np.testing.assert_allclose(Angles.invoke(image), want)


def test_dominant_point_distances_are_a_numpy_histogram():
    _, whole = leaf()
    image = mask_image(whole)
    points = np.array([(p.x, p.y) for p in DominantPointsDetection.invoke(image, 20.0)])
    lengths = distance.pdist(points)
    want = np.histogram(lengths, bins=6, range=(0, lengths.max()))[0] / lengths.size
    np.testing.assert_allclose(DominantPointsCharacterization.invoke(image, 6), want)


def test_vein_profile_of_path_openings():
    rows, cols = np.indices((24, 28))
    f = (smooth((24, 28)) // 2 + 90 * (np.abs(cols - rows) < 2)).astype(np.uint8)
    f[:, :4] = 0
    mask = f > 0
    square = np.ones((7, 7), dtype=bool)
    edge = ndi.binary_dilation(mask, square) ^ ndi.binary_erosion(mask, square, border_value=1)
    marker = ndi.grey_erosion(f, footprint=SQUARE, mode="constant", cval=255)
    g = morphology.reconstruction(marker, f, "dilation", SQUARE)
    marker = ndi.grey_dilation(g, footprint=SQUARE, mode="constant", cval=0)
    g = morphology.reconstruction(marker, g, "erosion", SQUARE).astype(int)
    cross = ndi.generate_binary_structure(2, 1)
    veins = g - ndi.grey_erosion(g, footprint=cross, mode="constant", cval=255)
    veins[edge] = 0

    def path_volume(length):
        opened = np.zeros_like(veins)
        for level in np.unique(veins[veins > 0]):
            binary = veins >= level
            # Path openings are checked against NetworkX in test_ground_truth_filters.py.
            paths = bools(BPathOpening.invoke(mask_image(binary), length))
            opened[paths] = level
        return opened.sum()

    want = [path_volume(3 + 4 * i) / veins.sum() for i in range(3)]
    np.testing.assert_allclose(VeinProfile.invoke(byte_image(f), 3, 3, 4), want)


@pytest.mark.parametrize("alpha", [10, 50])
def test_saliency_is_the_distance_to_local_mean_colour_averaged_over_zones(alpha):
    rgb = np.stack([smooth((20, 24), 5) for _ in range(3)], axis=2)
    image = byte_image(rgb)
    lab = doubles(XYZ2LAB.invoke(RGB2XYZ.invoke(image)))
    total = 0
    for size in (20 // 8, 20 // 4, 20 // 2):
        window = np.ones((2 * (size // 2) + 1,) * 2)
        count = ndi.correlate(np.ones((20, 24)), window, mode="constant")
        mean = np.stack(
            [ndi.correlate(lab[:, :, c], window, mode="constant") / count for c in range(3)], 2
        )
        total = total + np.sqrt(((mean - lab) ** 2).sum(2))
    zones = ints(ColorQFZRGBMarginal.invoke(image, alpha, alpha))
    saliency = np.minimum(np.floor(total / 3 + 0.5), 255)
    means = ndi.mean(saliency, zones, np.unique(zones))
    want = means[np.searchsorted(np.unique(zones), zones)].astype(int)
    assert np.array_equal(pixels(SaliencyMap.invoke(image, alpha)), want)


def test_singletons_take_the_label_of_the_closest_colour():
    labels = np.zeros((9, 9), dtype=np.int64)
    singles = [(1, 1), (1, 6), (5, 3), (7, 7)]
    for i, (y, x) in enumerate(singles):
        labels[y, x] = i + 1
    rgb = RNG.integers(0, 256, (9, 9, 3)).astype(np.uint8)
    image = IntegerImage(9, 9, 1)
    image.setIntArray(labels.ravel())
    want = labels.copy()
    for y, x in singles:
        around = [(v, u) for u in (x - 1, x, x + 1) for v in (y - 1, y, y + 1) if (v, u) != (y, x)]
        closest = min(around, key=lambda p: np.linalg.norm(rgb[p].astype(float) - rgb[y, x]))
        want[y, x] = labels[closest]
    assert np.array_equal(ints(MergeSingletons.invoke(image, byte_image(rgb))), want)


def test_berkeley_segmentation_files(tmp_path):
    want = ndi.zoom(RNG.integers(0, 4, (3, 4)), 3, order=0)
    runs = []
    for row, line in enumerate(want):
        starts = np.flatnonzero(np.diff(line, prepend=-1))
        for first, after in zip(starts, [*starts[1:], line.size]):
            runs.append(f"{line[first]} {row} {first} {after - 1}")
    path = tmp_path / "a.seg"
    path.write_text(f"width {want.shape[1]}\nheight {want.shape[0]}\ndata\n" + "\n".join(runs))
    assert np.array_equal(ints(Seg2Image.invoke(str(path))), want)


@pytest.mark.parametrize("bins", [2, 4, 8])
def test_contour_angles_are_a_numpy_histogram(bins):
    f = np.zeros((12, 12), dtype=bool)
    f[2:9, 3:10] = True
    # Clockwise round a square of side 6: straight (180 degrees) but for four right turns.
    angles = [180] * 20 + [CORNER] * 4
    want = np.histogram(angles, bins=bins, range=(-180, 180))[0] / 24
    np.testing.assert_allclose(AngleCodeHistogram.invoke(mask_image(f), bins, 1.0), want)


def zernike(f: np.ndarray) -> list[float]:
    """Magnitudes over the circumscribed disc, with SciPy's Jacobi polynomials."""
    y, x = np.indices(f.shape, dtype=float)
    x = (x - (f.shape[1] - 1) / 2) / (math.sqrt(2) * (f.shape[1] - 1) / 2)
    y = (y - (f.shape[0] - 1) / 2) / (math.sqrt(2) * (f.shape[0] - 1) / 2)
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    inside = r <= 1 + 1e-9
    moments = []
    for n, m in ORDERS:
        k = (n - m) // 2
        radial = (-1) ** k * r**m * special.eval_jacobi(k, m, 0, 1 - 2 * r**2)
        total = (f * radial * np.exp(1j * m * theta))[inside].sum()
        moments.append((n + 1) * abs(total) / f[inside].sum())
    return moments


def spectrum(f: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.fftshift(np.fft.fft2(f, norm="ortho")))


def test_zernike_moments_of_an_image_and_of_its_spectrum():
    f = smooth((15, 18)) / 255.0
    np.testing.assert_allclose(ZernikeMoments.invoke(double_image(f)), zernike(f), atol=1e-9)
    s = spectrum(f)
    s = (s - s.min()) / np.ptp(s)
    np.testing.assert_allclose(DFTZernikeMoments.invoke(double_image(f)), zernike(s), atol=1e-9)


def test_fourier_polar_fourier_keeps_the_whole_spectrum():
    f = smooth((16, 20)) / 255.0
    magnitude = spectrum(f)
    assert magnitude.max() > 1
    rho, theta = np.indices((round(math.hypot(16, 20)) // 2, 360), dtype=float)
    theta = np.radians(theta)
    x = np.clip(np.round(rho * np.cos(theta) + 10, 9), 0, 19)
    y = np.clip(np.round(rho * np.sin(theta) + 8, 9), 0, 15)
    polar = ndi.map_coordinates(magnitude, [np.floor(y + 0.5), np.floor(x + 0.5)], order=0)
    np.testing.assert_allclose(doubles(FPFT.invoke(double_image(f))), spectrum(polar), atol=1e-9)


def test_moments_of_horizontal_bands():
    _, whole = leaf()
    rows = np.nonzero(whole.any(axis=1))[0]
    edges = np.round(np.linspace(rows[0], rows[-1] + 1, 5)).astype(int)
    means = []
    for start, stop in zip(edges[:-1], edges[1:]):
        points = np.argwhere(whole[start:stop])
        radii = np.linalg.norm(points - points.mean(axis=0), axis=1)
        means.append(radii.mean())
    image = mask_image(whole)
    np.testing.assert_allclose(RegionalMomentsOfInertia.invoke(image, 4), means)


@pytest.mark.parametrize("radius", [2, 4])
def test_contour_neighbourhood_fill_ratios(radius):
    _, whole = leaf()
    border = whole & ~ndi.binary_erosion(whole, SQUARE)
    element = FlatSE.circle(radius).getCoords()
    footprint = np.zeros((2 * radius + 1,) * 2)
    for p in element:
        footprint[p.y + radius, p.x + radius] = 1
    ratio = ndi.correlate(whole.astype(float), footprint, mode="constant") / len(element)
    want = np.bincount(np.floor(ratio[border] * 7 + 0.5).astype(int), minlength=8) / border.sum()
    got = EdgeBackForeRatioHistogram.invoke(mask_image(whole), 8, radius)
    np.testing.assert_allclose(got, want)


@pytest.mark.parametrize("shape", [(16, 20), (15, 17)])
def test_angular_volumes_of_the_spectrum(shape):
    f = smooth(shape)
    zones = constrained_zones(f, 10, 10)
    values = np.unique(zones)
    flat = ndi.mean(f / 255.0, zones, values)[np.searchsorted(values, zones)]
    assert same_partition(ints(GrayQFZ.invoke(byte_image(f), 10, 10)), zones)
    magnitude = spectrum(flat)
    y, x = np.indices(shape)
    x, y = x - shape[1] // 2, shape[0] // 2 - y
    angle = np.mod(np.arctan2(y, x), np.pi)
    half = x >= 0
    want = sorted(
        magnitude[
            half & (angle >= i * np.pi / 5 - 1e-12) & (angle <= (i + 1) * np.pi / 5 + 1e-12)
        ].sum()
        / (magnitude.sum() / 2)
        for i in range(5)
    )
    got = OrderedAngularVolumesHistogram.invoke(byte_image(f), 5)
    np.testing.assert_allclose(got, want)


def test_gabor_statistics_are_those_of_scipy_convolution():
    f = smooth((20, 22)) / 255.0
    sigma = math.sqrt(math.log(2) / 2) * 3 / math.pi  # wavelength and bandwidth 1
    want = []
    for scale in (1, 2):
        size = scale * 60 // 2 + 1
        x, y = np.meshgrid(np.arange(size) - size // 2, np.arange(size) - size // 2)
        kernel = 0
        for turn in np.arange(6) * np.pi / 3:
            u = x * np.cos(turn) + y * np.sin(turn)
            v = -x * np.sin(turn) + y * np.cos(turn)
            envelope = np.exp(-((u / sigma) ** 2 + (v * 0.5 / sigma) ** 2) / 2)
            kernel = kernel + envelope * np.cos(2 * np.pi * u)
        response = ndi.convolve(f, kernel - kernel.mean(), mode="mirror")
        response = (response - response.min()) / np.ptp(response)
        want += [response.mean(), response.std()]
    got = RotationInvariantGaborFeatures.invoke(double_image(f), 2)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_covariance_of_spectral_moments():
    f = smooth((14, 17)) / 255.0

    def moment(a):
        magnitude = np.abs(np.fft.fft2(a, norm="ortho"))
        central = measure.moments_central(magnitude, order=2)
        return measure.moments_normalized(central, order=2)[0, 2]

    want = []
    for dx, dy in [(0, 1), (1, 1), (1, 0), (1, -1)]:
        for step in (1, 2, 3):
            pad = np.pad(f, step)
            one = np.roll(pad, (dy * step, dx * step), (0, 1))
            other = np.roll(pad, (-dy * step, -dx * step), (0, 1))
            pair = np.minimum(one, other)[step:-step, step:-step]
            want.append(moment(pair) / moment(f))
    got = SpatialMorphologicalCovarianceFFT.invoke(double_image(f), 3, 2, 0)
    np.testing.assert_allclose(got, want, atol=1e-9)


@pytest.mark.parametrize("size", [2, 3])
def test_extended_covariance_counts_the_winning_scales(size):
    f = RNG.random((13, 15))
    scales = range(1, size + 1)

    def footprint(se, radius):
        out = np.zeros((2 * radius + 1,) * 2, dtype=bool)
        for p in se.getCoords():
            out[p.y + radius, p.x + radius] = True
        return out

    def erode(a, fp):
        return ndi.grey_erosion(a, footprint=fp, mode="constant", cval=np.inf)

    def dilate(a, fp):
        return ndi.grey_dilation(a, footprint=fp, mode="constant", cval=-np.inf)

    def winners(stack, lowest=False):
        stack = np.asarray(stack)
        return stack.argmin(0) if lowest else np.where(stack.max(0) > 0, stack.argmax(0), 0)

    def counts(index, n=size):
        return list(np.bincount(np.ravel(index), minlength=n))

    discs = [footprint(FlatSE.circle(i), i) for i in scales]
    lengths = np.array([len(FlatSE.circle(i).getCoords()) for i in scales])[:, None, None]
    eroded = np.array([erode(f, fp) for fp in discs])
    dilated = np.array([dilate(f, fp) for fp in discs])
    want = counts(winners((f - eroded) / lengths)) + counts(winners((dilated - f) / lengths))

    opened = np.array([dilate(a, fp) for a, fp in zip(eroded, discs)])
    closed = np.array([erode(a, fp) for a, fp in zip(dilated, discs)])
    for residue in (np.abs(f - opened) / lengths, np.abs(closed - f) / lengths):
        first = winners(residue)
        rest = residue.copy()
        np.put_along_axis(rest, first[None], -1.0, 0)
        want += counts(first) + counts(rest.argmax(0))
    for family in (opened, closed):
        want += counts((np.abs(family - f) > 1e-8).sum(0), size + 1)

    pairs = [
        [footprint(se, i) for se in FlatSE.pointCouples(i)] for i in scales
    ]  # the two points and the centre, in each orientation
    openings = [np.array([dilate(erode(f, fp), fp) for fp in family]) for family in pairs]
    closings = [np.array([erode(dilate(f, fp), fp) for fp in family]) for family in pairs]

    def both(opening, closing, lowest=False):
        return counts(winners([opening(a) for a in openings], lowest)) + counts(
            winners([closing(a) for a in closings], lowest)
        )

    want += both(lambda a: a.max(0), lambda a: a.min(0))
    want += both(lambda a: a.min(0), lambda a: a.min(0))
    median = lambda a: np.sort(a, 0)[len(a) // 2]  # noqa: E731
    want += both(median, median)
    want += both(lambda a: a.var(0), lambda a: a.var(0))

    def spread(a):
        first = np.where(a.max(0) > 0, a.argmax(0), 0)
        apart = np.abs(first - a.argmin(0))
        return np.minimum(apart, len(a) - apart) / len(a) * np.pi

    want += both(spread, spread)
    got = ExtendedMorphologicalCovariance.invoke(double_image(f), size)
    np.testing.assert_allclose(got, np.array(want) / f.size)
