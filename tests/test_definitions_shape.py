"""Shape, leaf and stable-region descriptors against their definitions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morpha import BooleanImage, ByteImage, DoubleImage, GlobalException
from morpha.algorithms import features, plants, saliency, shape, statistical
from morpha.algorithms.conversion.RGB2XYZ import RGB2XYZ
from morpha.algorithms.conversion.XYZ2LAB import XYZ2LAB
from morpha.algorithms.flatzones.color.ColorQFZRGBMarginal import ColorQFZRGBMarginal
from morpha.algorithms.flatzones.gray.GrayQFZ import GrayQFZ
from morpha.util.se import FlatSE
from morpha.algorithms.shape._util import boundary


def _bytes(values: np.ndarray) -> ByteImage:
    height, width = values.shape[:2]
    img = ByteImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setByteArray(values.ravel())
    return img


def _mask(values: np.ndarray) -> BooleanImage:
    img = BooleanImage(values.shape[1], values.shape[0], 1)
    img.setBooleanArray(values.ravel())
    return img


def _array(img, shape_) -> np.ndarray:
    return img.getBooleanArray().reshape(shape_)


# ---------------------------------------------------------------------- stable regions
def _stable_regions(values: np.ndarray) -> np.ndarray:
    """Zones of the scale where a pixel's zone has lasted longest, if nine scales and 250 pixels."""
    zones = [
        GrayQFZ.invoke(_bytes(values), 10 * i, 10 * i).getIntArray().reshape(values.shape)
        for i in range(1, 16)
    ]
    areas = np.array([np.bincount(z.ravel())[z] for z in zones])
    chosen = [set() for _ in zones]
    for p in np.ndindex(values.shape):
        a = areas[(slice(None), *p)].tolist()
        lasted = []
        for s in range(15):
            run = 0
            while run <= s and abs(a[s] - a[s - run]) / a[s] < 0.2:
                run += 1
            lasted.append(run)
        best = lasted.index(max(lasted))
        if lasted[best] >= 9 and a[best] >= 250:
            chosen[best].add(int(zones[best][p]))
    return np.any([np.isin(z, list(c)) for z, c in zip(zones, chosen)], axis=0)


@pytest.mark.parametrize("contrast", [85, 90, 91, 95, 100])
@pytest.mark.parametrize("width", [24, 25])
def test_a_region_is_kept_from_nine_scales_and_250_pixels(contrast, width):
    values = np.zeros((30, 45), dtype=int) + 20
    values[5:15, 5 : 5 + width] += contrast
    values[14, 5] = 20  # 249 pixels of 250, 239 of 240
    values[14, 4] = 20 + contrast
    got = _array(features.QFZBasedStableRegions.invoke(_bytes(values)), values.shape)
    np.testing.assert_array_equal(got, _stable_regions(values))


@pytest.mark.parametrize("strip", [8, 9, 10, 11])
def test_stability_ends_when_the_area_changes_by_a_fifth(strip):
    values = np.zeros((40, 60), dtype=int)
    values[5:25, 5:25] = 200
    values[5 : 5 + 2 * strip, 25:30] = 155  # merges with the 400-pixel square from scale 5
    values[30:38, 5:50] = 100
    got = _array(features.QFZBasedStableRegions.invoke(_bytes(values)), values.shape)
    np.testing.assert_array_equal(got, _stable_regions(values))


@pytest.mark.parametrize("seed", range(4))
def test_stable_regions_of_random_blocks(seed):
    rng = np.random.default_rng(seed)
    values = np.kron(rng.integers(0, 256, (4, 5)), np.ones((11, 12), int))
    values = np.clip(values + rng.integers(0, 12, values.shape), 0, 255)
    got = _array(features.QFZBasedStableRegions.invoke(_bytes(values)), values.shape)
    np.testing.assert_array_equal(got, _stable_regions(values))


# ---------------------------------------------------------------------- petiole removal
def _leaf(*bars: tuple[int, int, int]) -> tuple[np.ndarray, list[np.ndarray]]:
    """A blade on rows 100 to 140 with bars of 3 columns, each given as (top, bottom, left)."""
    blade = np.zeros((240, 100), dtype=bool)
    blade[100:141, 20:81] = True
    parts = []
    for top, bottom, left in bars:
        part = np.zeros_like(blade)
        part[top : bottom + 1, left : left + 3] = True
        parts.append(part)
    return np.logical_or.reduce([blade, *parts]), parts


def _below(length: int, left: int = 40) -> tuple[int, int, int]:
    return 141, 141 + length, left


def _above(length: int, left: int = 60) -> tuple[int, int, int]:
    return 99 - length, 99, left


@pytest.mark.parametrize(
    "bars, removed",
    [
        ([_below(19)], None),
        ([_below(20)], 0),
        ([_below(20), _above(60)], 1),  # three times as long: the longest
        ([_below(20), _above(59)], 0),  # similar lengths: the lower one
        ([_above(59), _below(20)], 1),
        ([_below(30, 30), _below(30, 60)], 0),  # level with each other: the first
        ([_above(40, 30), _above(30, 60)], None),  # nothing hangs
    ],
)
def test_the_stalk_is_chosen_by_length_and_height(bars, removed):
    leaf, parts = _leaf(*bars)
    expected = leaf if removed is None else leaf & ~parts[removed]
    got = _array(plants.PetioleRemoval.invoke(_mask(leaf)), leaf.shape)
    np.testing.assert_array_equal(got, expected)


def test_leaf_angles_without_and_with_a_stalk():
    y, x = np.indices((91, 81))
    blade = (y >= 10) & (y <= 60) & (np.abs(x - 37) <= 16 + (y - 10) // 3)  # no narrow part
    got = plants.Angles.invoke(_mask(blade))
    assert got[4] == pytest.approx((90 - 10) / 64)
    leaf, _ = _leaf(_below(40))
    leaf[181:184, 40] = True  # the stalk ends in a single column
    leaf[99, 50] = True
    got = plants.Angles.invoke(_mask(leaf))
    assert got[4] == pytest.approx((141 - 99) / 60)


# ---------------------------------------------------------------------- contour
def _simplify(points: list[complex], epsilon: float) -> list[complex]:
    """Ramer-Douglas-Peucker on an open polyline, without its last point."""
    first, last = points[0], points[-1]
    if len(points) < 3:
        return [first]
    chord = last - first
    distances = [
        abs((chord.conjugate() * (p - first)).imag) / abs(chord) if chord else abs(p - first)
        for p in points[1:-1]
    ]
    i = distances.index(max(distances)) + 1
    if distances[i - 1] < epsilon:
        return [first]
    return _simplify(points[: i + 1], epsilon) + _simplify(points[i:], epsilon)


@pytest.mark.parametrize("epsilon", [0.0, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("seed", range(4))
def test_dominant_points_simplify_the_two_halves_of_the_contour(seed, epsilon):
    y, x = np.indices((24, 30))
    rng = np.random.default_rng(seed)
    mask = np.zeros((24, 30), dtype=bool)
    for cx, cy, r in zip(rng.integers(6, 24, 4), rng.integers(6, 18, 4), rng.integers(3, 8, 4)):
        mask |= np.abs(x - cx) + np.abs(y - cy) // 2 <= r
    img = _bytes(mask * 255)
    contour = [complex(*p) for p in boundary(_opened(mask))]
    far = max(range(len(contour)), key=lambda i: abs(contour[i] - contour[0]) ** 2)
    expected = _simplify(contour[: far + 1], epsilon)
    expected += _simplify(contour[far:] + contour[:1], epsilon)
    got = shape.DominantPointsDetection.invoke(img, epsilon)
    assert [complex(p.x, p.y) for p in got] == expected


def _opened(mask: np.ndarray) -> BooleanImage:
    padded = np.pad(mask, 2, "edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    eroded = windows.all(axis=(2, 3))
    dilated = np.lib.stride_tricks.sliding_window_view(eroded, (3, 3)).any(axis=(2, 3))
    return _mask(dilated)


@pytest.mark.parametrize("length", [1, 2, 7])
def test_contour_distances_are_resampled_around_the_contour(length):
    mask = np.zeros((9, 12), dtype=bool)
    mask[2:7, 2:10] = True
    points = np.array(boundary(_mask(mask)), dtype=float)
    distances = np.hypot(*(points - [5.5, 4.0]).T)
    n = distances.size
    expected = []
    for k in range(length):
        low, fraction = divmod(k * n / length, 1)
        expected.append(
            distances[int(low)] * (1 - fraction) + distances[(int(low) + 1) % n] * fraction
        )
    got = shape.CentroidContourDistance.invoke(_mask(mask), length)
    np.testing.assert_allclose(got, expected)


# ---------------------------------------------------------------------- shape
@pytest.mark.parametrize("seed", range(6))
def test_the_axis_of_symmetry_is_the_best_of_180_mirror_axes(seed):
    mask = np.random.default_rng(seed).random((9, 11)) < 0.4
    pixels = [(x, y) for y, x in zip(*np.nonzero(mask))]
    cx, cy = (sum(v) / len(pixels) for v in zip(*pixels))
    scores = []
    for degrees in range(180):
        c, s = math.cos(math.radians(2 * degrees)), math.sin(math.radians(2 * degrees))
        hits = 0
        for x, y in pixels:
            rx = math.floor(cx + c * (x - cx) + s * (y - cy) + 0.5)
            ry = math.floor(cy + s * (x - cx) - c * (y - cy) + 0.5)
            hits += 0 <= rx < 11 and 0 <= ry < 9 and bool(mask[ry, rx])
        scores.append(hits)
    assert shape.AxisOfSymmetry.invoke(_mask(mask)) == scores.index(max(scores))


@pytest.mark.parametrize("radius", [1, 2, 3])
def test_border_pixels_by_their_share_of_foreground(radius):
    mask = np.zeros((9, 12), dtype=bool)
    mask[0:6, 0:5] = True
    mask[3:9, 4:12] = True
    mask[0, 4] = False
    border = mask & ~_eroded(mask)  # outside the image is background
    coords = [(p.x, p.y) for p in FlatSE.circle(radius).getCoords()]
    expected = np.zeros(5)
    for y, x in zip(*np.nonzero(border)):
        inside = sum(
            0 <= x + dx < 12 and 0 <= y + dy < 9 and bool(mask[y + dy, x + dx]) for dx, dy in coords
        )
        expected[math.floor(inside / len(coords) * 4 + 0.5)] += 1
    got = shape.EdgeBackForeRatioHistogram.invoke(_mask(mask), 5, radius)
    np.testing.assert_allclose(got, expected / expected.sum())


def _eroded(mask: np.ndarray) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(np.pad(mask, 1), (3, 3)).all(axis=(2, 3))


@pytest.mark.parametrize("corner", [(2, 3), (11, 3), (2, 9), (7, 5)])
def test_rings_about_the_centroid_reach_the_nearest_side(corner):
    mask = np.zeros((15, 17), dtype=bool)
    left, top = corner
    mask[top : top + 5, left : left + 5] = True
    mask[top + 2, left + 2] = False
    cx, cy = left + 2, top + 2
    radius = min(cx, 16 - cx, cy, 14 - cy)
    y, x = np.nonzero(mask)
    distances = np.hypot(x - cx, y - cy)
    expected = [np.mean(distances <= radius * (i + 1) / 6 + 1e-9) for i in range(6)]
    np.testing.assert_allclose(shape.CircularWidthFactor.invoke(_mask(mask), 6), expected)


def test_the_first_count_of_components_is_at_the_start_size():
    mask = np.zeros((12, 20), dtype=bool)
    mask[1:4, 1:4] = mask[1:6, 6:11] = mask[1:9, 13:19] = True
    assert shape.MultiScaleCCCount.invoke(_mask(mask), 3, 2, 3) == [3, 2, 0]


def test_a_single_pixel_has_no_dispersion():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    assert shape.Dispersion.invoke(_mask(mask)) == 0.0


# ---------------------------------------------------------------------- saliency
@pytest.mark.parametrize("alpha", [None, 50, 120])
def test_saliency_is_the_contrast_with_three_neighbourhoods(alpha):
    rng = np.random.default_rng(26)
    values = np.repeat(np.repeat(rng.integers(0, 4, (8, 10, 3)), 4, 0), 4, 1) * 51
    img = _bytes(values)
    lab = XYZ2LAB.invoke(RGB2XYZ.invoke(img)).getDoubleArray().reshape(32, 40, 3)
    contrast = np.zeros((32, 40))
    for size in (4, 8, 16):
        r = size // 2
        for y, x in np.ndindex(32, 40):
            window = lab[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1]
            contrast[y, x] += np.linalg.norm(window.mean(axis=(0, 1)) - lab[y, x])
    contrast = np.minimum(np.floor(contrast / 3 + 0.5), 255)
    level = 50 if alpha is None else alpha
    regions = ColorQFZRGBMarginal.invoke(img, level, level).getIntArray().reshape(32, 40)
    expected = np.zeros((32, 40), int)
    for label in np.unique(regions):
        expected[regions == label] = int(contrast[regions == label].mean())
    got = (
        saliency.SaliencyMap.invoke(img)
        if alpha is None
        else saliency.SaliencyMap.invoke(img, alpha)
    )
    np.testing.assert_array_equal(got.getByteArray().reshape(32, 40), expected)


# ---------------------------------------------------------------------- statistics
@pytest.mark.parametrize("shape_", [(5, 1), (1, 5), (1, 1), (3, 4)])
def test_the_single_component_has_the_sample_variance(shape_):
    f = np.random.default_rng(27).random(shape_)
    img = DoubleImage(shape_[1], shape_[0], 1)
    img.setDoubleArray(f.ravel())
    pca = statistical.PCA()
    pca.preprocess(img)
    assert pca.eigenvalues == pytest.approx([f.var(ddof=1) if f.size > 1 else 0.0])


def test_two_colour_pixels_have_one_direction_of_variance():
    img = DoubleImage(2, 1, 3)
    img.setDoubleArray(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    pca = statistical.PCA()
    pca.preprocess(img)
    np.testing.assert_allclose(pca.eigenvalues, [0.5, 0, 0], atol=1e-12)
    np.testing.assert_allclose(np.array(pca.eigenvectors)[:, 0], [0, 1, 0], atol=1e-12)


@pytest.mark.parametrize(
    "vectors, mean",
    [([1.0, 0.0], [0.0, 0.0]), (np.eye(3), [0.0, 0.0]), (np.eye(2), [0.0, 0.0, 0.0])],
)
def test_reverse_pca_wants_a_basis_and_a_mean_of_every_channel(vectors, mean):
    with pytest.raises(GlobalException):
        statistical.ReversePCA.invoke(DoubleImage(2, 2, 2), vectors, mean)


@pytest.mark.parametrize("n, m", [(1, 0), (2, 4), (2, 1)])
def test_zernike_orders_must_have_the_same_parity(n, m):
    with pytest.raises(GlobalException):
        statistical.ZernikeMoment.invoke(_bytes(np.full((3, 3), 9)), n, m)


@pytest.mark.parametrize("order", [0, 9])
def test_there_are_eight_invariant_moments(order):
    with pytest.raises(GlobalException):
        statistical.InvariantMoment.invoke(_bytes(np.full((3, 3), 9)), order)
