"""Algorithms checked against their definitions, independently of recorded outputs."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from morpha import BooleanImage, ByteImage, DoubleImage, GlobalException
from morpha.algorithms.arithmetic.Subtraction import Subtraction
from morpha.algorithms.flatzones.gray import GrayQFZ
from morpha.algorithms.frequential.FFT import FFT
from morpha.algorithms.mm.binary.DistanceTransform import DistanceTransform
from morpha.algorithms.mm.binary.geo.BFillHole import BFillHole
from morpha.algorithms.mm.gray import GDilation, GErosion, GRankFilter
from morpha.algorithms.mm.gray.geo.GFillHole import GFillHole
from morpha.algorithms.mm.multi.connected.attribute.MultiArea import MultiArea
from morpha.algorithms.mm.multi.connected.MMaxTreeNonIncrAttrOpening import (
    MMaxTreeNonIncrAttrOpening,
)
from morpha.algorithms.statistical.NMSE import NMSE
from morpha.util.ordering.Lexico import Lexico
from morpha.util.se.FlatSE import FlatSE

RNG = np.random.default_rng(7)


def byte_image(values: np.ndarray) -> ByteImage:
    ydim, xdim, cdim = np.atleast_3d(values).shape
    img = ByteImage(xdim, ydim, cdim)
    img.setByteArray(np.asarray(values).reshape(-1))
    return img


def pixels(img) -> np.ndarray:
    return img.getByteArray().reshape(img.getYDim(), img.getXDim())


def mask_image(mask: np.ndarray) -> BooleanImage:
    img = BooleanImage(mask.shape[1], mask.shape[0], 1)
    img.setBooleanArray(mask.reshape(-1))
    return img


def test_boolean_image_reads_true_as_high():
    img = mask_image(np.array([[True, False]]))
    assert [img.getByte(0), img.getByte(1)] == [255, 0]
    assert [img.getDouble(0), img.getDouble(1)] == [1.0, 0.0]
    difference = Subtraction.invoke(img, mask_image(np.array([[False, False]])))
    assert difference.getBooleanArray().tolist() == [True, False]


@pytest.mark.parametrize("se", [FlatSE.square(3), FlatSE.cross(5), FlatSE.disk(2)])
@pytest.mark.parametrize("op,pick", [(GDilation, max), (GErosion, min)])
def test_flat_dilation_and_erosion_match_brute_force(se, op, pick):
    f = RNG.integers(0, 256, (9, 11))
    offsets = [(p.x, p.y) for p in se.getCoords()]
    sign = -1 if op is GDilation else 1
    want = [
        [
            pick(
                f[y + sign * dy, x + sign * dx]
                for dx, dy in offsets
                if 0 <= x + sign * dx < 11 and 0 <= y + sign * dy < 9
            )
            for x in range(11)
        ]
        for y in range(9)
    ]
    assert pixels(op.invoke(byte_image(f), se)).tolist() == want


def test_rank_filter_uses_the_whole_window():
    f = RNG.integers(0, 256, (7, 8))
    padded = np.pad(f, 1, mode="edge")
    want = [[sorted(padded[y : y + 3, x : x + 3].ravel())[4] for x in range(8)] for y in range(7)]
    assert pixels(GRankFilter.invoke(byte_image(f), FlatSE.square(3), 4)).tolist() == want


@pytest.mark.parametrize("shape", [(8, 16), (7, 10)])
def test_fft_magnitude_matches_numpy(shape):
    f = RNG.random(shape)
    img = DoubleImage(shape[1], shape[0], 1)
    img.setDoubleArray(f.reshape(-1))
    magnitude = FFT.invoke(img, False, 2)[0].getDoubleArray().reshape(shape)
    np.testing.assert_allclose(magnitude, np.abs(np.fft.fft2(f, norm="ortho")), atol=1e-12)


def test_fill_hole():
    ring = np.zeros((7, 7), dtype=bool)
    ring[1:6, 1:6] = True
    ring[2:5, 2:5] = False
    want = np.zeros((7, 7), dtype=bool)
    want[1:6, 1:6] = True
    got = BFillHole.invoke(mask_image(ring)).getBooleanArray().reshape(7, 7)
    assert got.tolist() == want.tolist()
    grey = np.where(ring, 200, 10)
    assert pixels(GFillHole.invoke(byte_image(grey))).tolist() == np.where(want, 200, 10).tolist()


def test_distance_transform_is_the_chessboard_distance():
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 1:8] = True
    got = pixels(DistanceTransform.invoke(mask_image(mask), DistanceTransform.CHESSBOARD))
    background = [
        (y, x)
        for y, x in product(range(-1, 10), repeat=2)
        if not (0 <= y < 9 and 0 <= x < 9 and mask[y, x])
    ]
    for y, x in product(range(9), repeat=2):
        assert got[y, x] == min(max(abs(y - v), abs(x - u)) for v, u in background)


def test_alpha_omega_zones_match_brute_force():
    f = RNG.integers(0, 6, (6, 6))
    alpha, omega = 2, 3

    def component(p, a):
        seen, stack = {p}, [p]
        while stack:
            y, x = stack.pop()
            for v, u in product(
                range(max(y - 1, 0), min(y + 2, 6)), range(max(x - 1, 0), min(x + 2, 6))
            ):
                if (v, u) not in seen and abs(int(f[v, u]) - int(f[y, x])) <= a:
                    seen.add((v, u))
                    stack.append((v, u))
        return frozenset(seen)

    def zone(p):
        for a in range(alpha, -1, -1):
            region = component(p, a)
            values = [f[q] for q in region]
            if max(values) - min(values) <= omega:
                return region

    labels = GrayQFZ.invoke(byte_image(f), alpha, omega).getIntArray().reshape(6, 6)
    for p in product(range(6), repeat=2):
        same = {tuple(q) for q in np.argwhere(labels == labels[p])}
        assert same == zone(p)


def test_vector_max_tree_handles_many_levels():
    # More distinct colours than Python's default recursion limit.
    f = np.arange(48 * 48)
    values = np.stack([f // 256, f % 256, f % 256], axis=-1).reshape(48, 48, 3)
    img = byte_image(values)
    out = MMaxTreeNonIncrAttrOpening.invoke(img, MultiArea(1), Lexico(), 3)
    assert out.getByteArray().tolist() == img.getByteArray().tolist()


def test_nmse():
    a = byte_image(np.full((4, 4), 100))
    b = byte_image(np.full((4, 4), 50))
    assert NMSE.invoke(a, a) == 0.0
    assert NMSE.invoke(a, b) == pytest.approx(0.25)


def test_invoke_raises_on_bad_input():
    with pytest.raises(GlobalException):
        GrayQFZ.invoke(byte_image(np.zeros((4, 4, 3))), 1, 1)


@pytest.mark.parametrize("distance, order", [(0, np.inf), (1, 1)])
def test_feature_transform_is_the_distance_to_the_foreground(distance, order):
    from morpha.algorithms.mm.binary import FeatureTransform

    mask = np.random.default_rng(3).random((11, 14)) < 0.08
    foreground = np.argwhere(mask)
    expected = [
        [np.linalg.norm(foreground - (y, x), ord=order, axis=1).min() for x in range(14)]
        for y in range(11)
    ]
    # The two metrics differ, so matching the wrong one fails.
    assert np.array_equal(pixels(FeatureTransform.invoke(mask_image(mask), distance)), expected)


def test_mean_shift_replaces_each_cluster_with_its_mean():
    from morpha import from_numpy
    from morpha.algorithms.segmentation import MeanShift

    image = np.zeros((4, 4, 3), np.uint8)
    image[:, :2] = (10, 10, 10)
    image[0, 0] = (18, 10, 10)
    image[:, 2:] = (200, 100, 50)
    expected = image.copy()
    expected[:, :2] = (11, 10, 10)  # seven pixels at 10 and one at 18
    assert np.array_equal(MeanShift.invoke(from_numpy(image), 0.1).to_numpy(), expected)


def test_dispersion_is_the_farthest_over_the_nearest_contour_distance():
    from morpha.algorithms.shape import Dispersion

    mask = np.zeros((15, 25), bool)
    mask[4:11, 5:20] = True  # half sides 3 and 7 around (12, 7)
    assert Dispersion.invoke(mask_image(mask)) == pytest.approx(np.hypot(7, 3) / 3)


def test_edge_ratio_histogram_counts_each_contour_pixel_once():
    from morpha.algorithms.shape import EdgeBackForeRatioHistogram
    from morpha.util.se.FlatSE import FlatSE

    mask = np.zeros((15, 25), bool)
    mask[4:11, 5:20] = True
    offsets = [(p.x, p.y) for p in FlatSE.circle(2).getCoords()]
    contour = [(y, x) for y, x in np.argwhere(mask) if y in (4, 10) or x in (5, 19)]
    expected = np.zeros(5)
    for y, x in contour:
        ratio = sum(bool(mask[y - dy, x - dx]) for dx, dy in offsets) / len(offsets)
        expected[int(ratio * 4 + 0.5)] += 1
    result = EdgeBackForeRatioHistogram.invoke(mask_image(mask), 5, 2)
    assert result == pytest.approx(expected / len(contour))


def test_autocorrelogram_matches_brute_force():
    from morpha import from_numpy
    from morpha.algorithms.color import AutoCorrelogramHSY733

    image = np.random.default_rng(4).integers(0, 2, (10, 12, 3)).astype(np.uint8)
    index = image @ np.array([9, 3, 1])
    expected = np.zeros((4, 63))
    for d, dist in enumerate((1, 3, 5, 7)):
        for (y, x), color in np.ndenumerate(index):
            for dy in range(-dist, dist + 1):
                for dx in range(-dist, dist + 1):
                    inside = 0 <= y + dy < 10 and 0 <= x + dx < 12
                    if max(abs(dx), abs(dy)) == dist and inside:
                        expected[d, color] += index[y + dy, x + dx] == color
        count = np.bincount(index.ravel(), minlength=63)
        expected[d, count > 0] /= 8 * dist * count[count > 0]
    result = AutoCorrelogramHSY733.invoke(from_numpy(image))
    assert result == pytest.approx(expected.ravel())
