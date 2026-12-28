"""Flat zones, tree attributes and segmentation operators against brute force."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from morpha import ByteImage, DoubleImage, GlobalException, IntegerImage
from morpha.algorithms.flatzones.angular.AngularQFZ import AngularQFZ
from morpha.algorithms.flatzones.gray.GrayQFZ import GrayQFZ
from morpha.algorithms.hierarchy.MaxTree import MaxTree
from morpha.algorithms.segmentation.HysteresisThreshold import HysteresisThreshold
from morpha.algorithms.segmentation.LabelsToMeanHue import LabelsToMeanHue
from morpha.algorithms.segmentation.MarkerBasedWatershed import MarkerBasedWatershed
from morpha.algorithms.segmentation.MeanShift import MeanShift, _prune
from morpha.algorithms.segmentation.MergeSingletons import MergeSingletons
from morpha.algorithms.segmentation.Seg2Image import Seg2Image
from morpha.algorithms.segmentation.Threshold import Threshold


def _bytes(values: np.ndarray) -> ByteImage:
    height, width = values.shape[:2]
    img = ByteImage(width, height, 1 if values.ndim == 2 else values.shape[2])
    img.setByteArray(values.ravel())
    return img


def _double(values: np.ndarray) -> DoubleImage:
    height, width = values.shape
    img = DoubleImage(width, height, 1)
    img.setDoubleArray(values.ravel())
    return img


def _integer(values: np.ndarray) -> IntegerImage:
    height, width = values.shape
    img = IntegerImage(width, height, 1)
    img.setIntArray(values.ravel())
    return img


def _adjacent(shape, y: int, x: int, connectivity: int = 8):
    for dy, dx in product((-1, 0, 1), repeat=2):
        if (dy or dx) and (connectivity == 8 or not (dy and dx)):
            if 0 <= y + dy < shape[0] and 0 <= x + dx < shape[1]:
                yield y + dy, x + dx


def _component(shape, start, linked, connectivity: int = 8) -> frozenset:
    found, stack = {start}, [start]
    while stack:
        here = stack.pop()
        for there in _adjacent(shape, *here, connectivity):
            if there not in found and linked(here, there):
                found.add(there)
                stack.append(there)
    return frozenset(found)


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = set(zip(a.ravel().tolist(), b.ravel().tolist()))
    return len(pairs) == len(set(a.ravel().tolist())) == len(set(b.ravel().tolist()))


# ---------------------------------------------------------------------- flat zones
def _constrained(values: np.ndarray, distance, alpha, omega, connectivity: int) -> np.ndarray:
    """Each pixel's largest quasi-flat zone, at most ``alpha``, whose values are within ``omega``."""
    shape = values.shape
    steps = {
        distance(values[p], values[q])
        for p in np.ndindex(shape)
        for q in _adjacent(shape, *p, connectivity)
    }
    out = np.full(shape, -1)
    for index, p in enumerate(np.ndindex(shape)):
        if out[p] >= 0:
            continue
        for level in sorted({0, *(s for s in steps if s <= alpha)}, reverse=True):
            zone = _component(
                shape, p, lambda a, b: distance(values[a], values[b]) <= level, connectivity
            )
            if max(distance(values[a], values[b]) for a in zone for b in zone) <= omega:
                break
        else:
            zone = frozenset([p])
        for q in zone:
            out[q] = index
    return out


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("shape", [(5, 6), (1, 9), (9, 1)])
def test_gray_constrained_zones(shape, connectivity):
    values = np.random.default_rng(10).integers(0, 40, shape)
    for alpha, omega in [(0, 0), (5, 5), (10, 12), (40, 15), (255, 255)]:
        expected = _constrained(
            values, lambda a, b: abs(int(a) - int(b)), alpha, omega, connectivity
        )
        got = GrayQFZ.invoke(_bytes(values), alpha, omega, connectivity).to_numpy()
        assert _same_partition(got, expected), (alpha, omega)


@pytest.mark.parametrize("shape", [(5, 6), (1, 12)])
def test_hue_constrained_zones(shape):
    def around(a, b):
        d = abs(a - b)
        return min(d, 1 - d)

    # Sixty-fourths, so that differences and their complements are exact.
    rng = np.random.default_rng(11)
    for _ in range(6):
        values = (rng.integers(0, 30, shape) - 15) % 64 / 64
        for alpha, omega in [(0.0, 0.0), (0.125, 0.125), (0.25, 0.1875), (1.0, 0.25), (1.0, 1.0)]:
            expected = _constrained(values, around, alpha, omega, 8)
            got = AngularQFZ.invoke(_double(values), alpha, omega, 8).to_numpy()
            assert _same_partition(got, expected), (alpha, omega)


@pytest.mark.parametrize("operator, top", [(GrayQFZ, 255), (AngularQFZ, 1)])
def test_the_range_parameters_are_bounded(operator, top):
    img = _bytes(np.arange(9).reshape(3, 3))
    for alpha, omega in [(0, 0), (top, top)]:
        operator.invoke(img, alpha, omega)
    for alpha, omega in [(-1, 0), (0, -1), (top + 1, 0), (0, top + 1)]:
        with pytest.raises(GlobalException):
            operator.invoke(img, alpha, omega)


# ---------------------------------------------------------------------- trees
def test_tree_volume_sums_the_contrast_over_each_subtree():
    img = _bytes(np.random.default_rng(12).integers(0, 6, (6, 7)))
    tree = MaxTree.invoke(img)
    parent, altitude, area = tree.parent, tree.altitude, tree.area()
    expected = np.zeros(tree.size)
    for node in range(tree.size):
        ancestor = node
        while True:
            expected[ancestor] += area[node] * abs(altitude[node] - altitude[parent[node]])
            if parent[ancestor] == ancestor:
                break
            ancestor = parent[ancestor]
    np.testing.assert_allclose(tree.volume(), expected)


# ---------------------------------------------------------------------- watershed
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("shape", [(5, 5), (1, 7), (7, 1)])
def test_flooding_a_plateau_gives_the_nearer_marker(shape, connectivity):
    combine = max if connectivity == 8 else sum
    cells = list(np.ndindex(shape))
    for a, b in product(cells, cells):
        if combine((abs(a[0] - b[0]), abs(a[1] - b[1]))) < 2:
            continue  # touching markers are one marker
        levels = np.full(shape, 9)
        levels[a] = levels[b] = 0
        got = MarkerBasedWatershed.invoke(_bytes(levels), connectivity).to_numpy()
        for p in cells:
            to_a, to_b = (combine((abs(p[0] - m[0]), abs(p[1] - m[1]))) for m in (a, b))
            if to_a != to_b:
                assert got[p] == got[a if to_a < to_b else b], (a, b, p)


# ---------------------------------------------------------------------- merging
@pytest.mark.parametrize("shape", [(5, 6), (1, 8), (8, 1)])
def test_a_singleton_takes_the_label_of_the_most_similar_neighbour(shape):
    rng = np.random.default_rng(13)
    for _ in range(20):
        labels = rng.integers(0, 6, shape)
        original = rng.permutation(np.arange(labels.size) * 5 % 251).reshape(shape)
        expected = labels.copy()
        for y, x in np.ndindex(shape):
            near = list(_adjacent(shape, y, x))
            if any(expected[q] == expected[y, x] for q in near):
                continue
            if near:
                # The first nearest, column by column.
                best = min(near, key=lambda q: (abs(int(original[q] - original[y, x])), q[1], q[0]))
                expected[y, x] = expected[best]
        got = MergeSingletons.invoke(_integer(labels), _bytes(original))
        np.testing.assert_array_equal(got.to_numpy(), expected)


def _merge_small(labels: np.ndarray, colors: np.ndarray, minimum: int) -> np.ndarray:
    shape = labels.shape
    region = np.full(shape, -1)
    for index, p in enumerate(np.ndindex(shape)):
        if region[p] < 0:
            for q in _component(shape, p, lambda a, b: labels[a] == labels[b]):
                region[q] = index
    flat = region.ravel()
    while True:
        sizes = {r: int((flat == r).sum()) for r in set(flat.tolist())}
        small = sorted((n, r) for r, n in sizes.items() if n < minimum)
        if not small or len(sizes) == 1:
            return region
        r = small[0][1]
        near = {
            int(region[q])
            for p in zip(*np.nonzero(region == r))
            for q in _adjacent(shape, *p)
            if region[q] != r
        }
        mean = colors[flat == r].mean(axis=0)
        into = min(near, key=lambda o: (np.square(colors[flat == o].mean(axis=0) - mean).sum(), o))
        region[region == r] = into


@pytest.mark.parametrize("shape", [(6, 7), (1, 10), (10, 1)])
def test_mean_shift_pruning_merges_small_regions(shape):
    rng = np.random.default_rng(14)
    for minimum in (2, 3, 5, 100):
        for _ in range(10):
            labels = rng.integers(0, 3, shape)
            colors = rng.random((labels.size, 3))
            got = _prune(labels.ravel(), colors, shape[1], minimum).reshape(shape)
            assert _same_partition(got, _merge_small(labels, colors, minimum))


def test_mean_shift_with_a_large_minimum_leaves_one_region():
    img = _bytes(np.random.default_rng(15).integers(0, 256, (5, 6, 3)))
    out = MeanShift.invoke(img, 2.0, 5.0, 1000).to_numpy()
    mean = img.to_numpy().reshape(-1, 3).mean(axis=0)
    np.testing.assert_array_equal(out, np.broadcast_to(np.floor(mean + 0.5), out.shape))


def test_mean_hue_goes_around_the_circle():
    hues = np.array([[0.9, 0.99, 0.2, 0.3], [0.95, 0.05, 0.4, 0.7]])
    labels = np.array([[1, 2, 3, 3], [1, 2, 3, 4]])
    got = LabelsToMeanHue.invoke(_integer(labels), _double(hues)).getDoubleArray().reshape(2, 4)
    for label in range(1, 5):
        mean = np.angle(np.exp(2j * np.pi * hues[labels == label]).sum()) / (2 * np.pi)
        np.testing.assert_allclose(got[labels == label], mean % 1.0)


# ---------------------------------------------------------------------- thresholds
def test_thresholds_allow_for_rounding():
    img = _double(np.array([[0.5 - 2e-8, 0.5 - 5e-9, 0.5, 0.6]]))
    assert Threshold.invoke(img, 0.5).getBooleanArray().tolist() == [False, True, True, True]
    for low in (0.6, 0.7):
        with pytest.raises(GlobalException):
            HysteresisThreshold.invoke(img, low, 0.6)
    # Weak from ``low``, strong from ``high``, each within the same tolerance.
    img = _double(np.array([[0.2 - 5e-9, 0.6, 0.0, 0.2 - 2e-8, 0.6, 0.0, 0.2, 0.6 - 2e-8]]))
    got = HysteresisThreshold.invoke(img, 0.2, 0.6).getBooleanArray().tolist()
    assert got == [True, True, False, False, True, False, False, False]
    img = _double(np.array([[0.6 - 5e-9, 0.2]]))
    assert HysteresisThreshold.invoke(img, 0.2, 0.6).getBooleanArray().tolist() == [True, True]


# ---------------------------------------------------------------------- segmentation files
def _read(tmp_path, text: str):
    path = tmp_path / "a.seg"
    path.write_bytes(text.encode())
    return Seg2Image.invoke(str(path))


def test_runs_of_a_segmentation_file(tmp_path):
    header = "format ascii cr\r\nwidth 3\r\nheight 2\r\ndata\r\n"
    got = _read(tmp_path, header + "1 0 0 1\r\n\r\n2 0 2 2\r\n3 1 0 2\r\n")
    assert got.to_numpy().tolist() == [[1, 1, 2], [3, 3, 3]]
    full = "1 0 0 2\n1 1 0 2\n"
    for text in [
        "height 2\ndata\n" + full,
        "width 3\ndata\n" + full,
        header + full + "1 2 0 0\n",
        header + full + "1 0 2 3\n",
        header + full + "1 0 -1 0\n",
        header + "1 0 0 2\n",
    ]:
        with pytest.raises(GlobalException):
            _read(tmp_path, text)
