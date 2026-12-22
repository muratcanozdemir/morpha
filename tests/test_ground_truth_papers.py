"""Results compared with the formulas and pseudo-code of the papers, transcribed here, where no
library follows them."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image, ints, pixels

from morpha import from_numpy
from morpha.algorithms import color, texture
from morpha.algorithms.hierarchy import WatershedHierarchy
from morpha.algorithms.hough.HoughTransformLine import HoughTransformLine
from morpha.algorithms.mm.gray.connected.attribute.Sdev import Sdev
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrClosing import (
    GMaxTreeNonIncrAttrClosing,
)
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrOpening import (
    GMaxTreeNonIncrAttrOpening as Opening,
)
from morpha.algorithms.segmentation.Watershed import Watershed
from morpha.util.se.FlatSE import FlatSE

RNG = np.random.default_rng(83)


def vincent_soille(f: np.ndarray, connectivity: int) -> np.ndarray:
    """The pseudo-code of Vincent and Soille (1991), with the usual correction: a pixel on a
    line only because a neighbour is may still join a basin."""
    offsets = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    if connectivity == 8:
        offsets += [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    offsets.sort()

    def neighbours(p):
        for dy, dx in offsets:
            y, x = p[0] + dy, p[1] + dx
            if 0 <= y < f.shape[0] and 0 <= x < f.shape[1]:
                yield y, x

    mask, watershed = -2, 0
    labels = np.full(f.shape, -1)
    distance = np.zeros(f.shape, dtype=int)
    count = 0
    for h in np.unique(f):
        level = sorted((tuple(p) for p in np.argwhere(f == h)), key=lambda p: (p[1], p[0]))
        queue = deque()
        for p in level:
            labels[p] = mask
            if any(labels[q] >= 0 for q in neighbours(p)):
                distance[p] = 1
                queue.append(p)
        current = 1
        while queue:
            for _ in range(len(queue)):
                p = queue.popleft()
                flag = False
                for q in neighbours(p):
                    if distance[q] < current and labels[q] >= 0:
                        if labels[q] > 0:
                            if labels[p] == mask or (labels[p] == watershed and flag):
                                labels[p] = labels[q]
                            elif labels[p] > 0 and labels[p] != labels[q]:
                                labels[p], flag = watershed, False
                        elif labels[p] == mask:
                            labels[p], flag = watershed, True
                    elif labels[q] == mask and distance[q] == 0:
                        distance[q] = current + 1
                        queue.append(q)
            current += 1
        for p in level:
            distance[p] = 0
            if labels[p] != mask:
                continue
            count += 1
            labels[p] = count
            flood = deque([p])
            while flood:
                for q in neighbours(flood.popleft()):
                    if labels[q] == mask:
                        labels[q] = count
                        flood.append(q)
    return labels


def first_appearance(labels: np.ndarray) -> list[int]:
    seen = {0: 0}
    return [seen.setdefault(v, len(seen)) for v in labels.ravel().tolist()]


@pytest.mark.parametrize("levels", [2, 4, 32, 256])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_watershed_follows_vincent_and_soille(connectivity, levels):
    for _ in range(20):
        f = RNG.integers(0, levels, (11, 13)).astype(np.uint8)
        got = ints(Watershed.invoke(byte_image(f), connectivity))
        assert first_appearance(got) == first_appearance(vincent_soille(f, connectivity))


def test_watershed_shares_a_plateau_by_geodesic_distance():
    got = ints(Watershed.invoke(byte_image(np.array([[0, 1, 1, 0]], np.uint8)), 8))
    assert got.tolist() == [[1, 1, 2, 2]]


def test_colour_moment_invariant_d12_4():
    # Mindru et al. (2004), table 1; M[pq][ab] is the sum of x^p y^q R^a B^b.
    f = RNG.random((9, 11, 3))
    y, x = np.mgrid[:9, :11]

    def m(p, q, a, b):
        return (x**p * y**q * f[:, :, 0] ** a * f[:, :, 2] ** b).sum()

    top = (
        m(1, 0, 2, 0) * m(0, 1, 0, 1) * m(0, 0, 0, 0)
        + m(1, 0, 0, 1) * m(0, 1, 0, 0) * m(0, 0, 2, 0)
        + m(1, 0, 0, 0) * m(0, 1, 2, 0) * m(0, 0, 0, 1)
        - m(1, 0, 2, 0) * m(0, 1, 0, 0) * m(0, 0, 0, 1)
        - m(1, 0, 0, 1) * m(0, 1, 2, 0) * m(0, 0, 0, 0)
        - m(1, 0, 0, 0) * m(0, 1, 0, 1) * m(0, 0, 2, 0)
    )
    got = color.ColorMomentInvariants.invoke(double_image(f))
    assert len(got) == 21
    assert got[20] == pytest.approx(top / (m(0, 0, 2, 0) * m(0, 0, 0, 1) * m(0, 0, 0, 0)))


def test_multi_texton_histogram_bins_are_equally_wide():
    # 64 and 128 open the second and third quarter of a channel.
    for low, high in [(63, 64), (127, 128), (191, 192)]:
        first, second = (
            texture.MultiTextonHistogram.invoke(byte_image(np.full((8, 8, 3), v, np.uint8)))
            for v in (low, high)
        )
        assert np.flatnonzero(first[:64]).tolist() != np.flatnonzero(second[:64]).tolist()


def test_colour_structure_spreads_its_window_on_large_images():
    # 512 x 512 pixels are sampled every second one (Manjunath et al. (2001), equation 8).
    f = (RNG.integers(0, 4, (512, 512, 3)) * 64).astype(np.uint8)
    got = color.ColorStructureRGB64.invoke(byte_image(f))
    assert got == color.ColorStructureRGB64.invoke(byte_image(f[::2, ::2]))


def test_attribute_profiles_filter_by_the_subtractive_rule():
    f = RNG.integers(0, 6, (12, 13)).astype(np.uint8) * 40
    image = byte_image(f)
    got = texture.AttributeProfile.invoke(image, [Sdev(30)], 0)
    want = [
        pixels(op.invoke(image, Sdev(30), Opening.SUBTRACTIVE)).sum() / f.sum()
        for op in (Opening, GMaxTreeNonIncrAttrClosing)
    ]
    assert got == pytest.approx(want)


def test_hough_line_counts_every_vote():
    f = np.zeros((600, 20))
    f[:, 10:] = 1.0
    assert ints(HoughTransformLine.invoke(double_image(f))).max() >= 600


@pytest.mark.parametrize("levels", [4, 20, 256])
def test_dynamics_hierarchy_keeps_the_minima_of_higher_dynamics(levels):
    # Najman and Schmitt (1996): thresholding the saliency at t leaves one region per
    # minimum whose dynamics exceeds t, and the deepest one. The gradient is on the edges
    # of the grid, as in Cousty and Najman (2011).
    nx = reference("networkx")
    for _ in range(40):
        height, width = RNG.integers(2, 8, 2)
        f = RNG.integers(0, levels, (height, width)).astype(np.uint8)
        edges = {
            (a, b): abs(int(f[a]) - int(f[b])) for a, b in nx.grid_2d_graph(height, width).edges
        }
        weights = sorted(set(edges.values()))
        minima = []  # (level, a pixel) of each plateau of edges with nothing lower beside it
        for level in weights:
            flat = nx.Graph([e for e, w in edges.items() if w == level])
            for part in nx.connected_components(flat):
                if all(w >= level for e, w in edges.items() if part & set(e)):
                    minima.append((level, next(iter(part))))
        dynamics = {}
        for level in weights:
            flooded = nx.Graph([e for e, w in edges.items() if w <= level])
            for part in nx.connected_components(flooded):
                alive = sorted(m for m in minima if m[1] in part and m not in dynamics)
                for minimum in alive[1:]:
                    dynamics[minimum] = level - minimum[0]
        tree = WatershedHierarchy.invoke(from_numpy(f), "dynamics")
        for t in {0, *dynamics.values()}:
            regions = len(np.unique(ints(tree.cut(t))))
            assert regions == 1 + sum(d > t for d in dynamics.values()), (f.tolist(), t)


def test_bic_classifies_and_normalises_as_in_the_paper():
    # Stehling et al. (2002), section 3.1: a pixel on the edge of the image, or with a
    # 4-neighbour of another colour, is a border pixel.
    f = np.zeros((5, 6, 3), np.uint8)
    f[:, 4:] = 200  # colour 63; the rest is colour 0
    got = color.BIC.invoke(byte_image(f))
    interior, border = np.zeros(64), np.zeros(64)
    interior[0] = 6  # rows 1..3 of columns 1 and 2
    border[0], border[63] = 14, 10  # column 4 is beside another colour, column 5 is the edge
    np.testing.assert_allclose(got, np.r_[interior, border] / 30)


@pytest.mark.parametrize("size", [1, 3, 4])
def test_circle_covariance_histograms_follow_korkmaz_and_aptoula(size):
    # Equations 3 to 5: the radius of the circle that changes a pixel most, per pixel of the
    # circle, and the radius that changes it second most.
    ndi = reference("scipy.ndimage")
    f = RNG.integers(0, 5, (14, 15)).astype(float) / 4
    circles = []
    for radius in range(1, size + 1):
        offsets = {(p.y, p.x) for p in FlatSE.circle(radius).getCoords()}
        circle = np.zeros((2 * radius + 1,) * 2, dtype=bool)
        for y, x in offsets:
            circle[y + radius, x + radius] = True
        circles.append(circle)

    def erode(g, b):
        return ndi.grey_erosion(g, footprint=b, mode="constant", cval=np.inf)

    def dilate(g, b):
        return ndi.grey_dilation(g, footprint=b[::-1, ::-1], mode="constant", cval=-np.inf)

    def histograms(operator, ranks):
        change = np.stack([np.abs(f - operator(b)) / b.sum() for b in circles])
        order = np.argsort(-change, axis=0, kind="stable")  # ties: the smaller radius
        return [
            np.bincount(order[min(k, size - 1)].ravel(), minlength=size) / f.size for k in ranks
        ]

    want = np.concatenate(
        histograms(lambda b: erode(f, b), [0])
        + histograms(lambda b: dilate(f, b), [0])
        + histograms(lambda b: dilate(erode(f, b), b), [0, 1])
        + histograms(lambda b: erode(dilate(f, b), b), [0, 1])
    )
    got = texture.ExtendedMorphologicalCovariance.invoke(double_image(f), size)
    np.testing.assert_allclose(got[: 6 * size], want)


@pytest.mark.parametrize("size", [2, 3])
def test_a_flat_image_has_its_second_largest_change_at_the_second_radius(size):
    got = texture.ExtendedMorphologicalCovariance.invoke(double_image(np.full((6, 6), 0.5)), size)
    first = [1.0] + [0.0] * (size - 1)
    second = [0.0, 1.0] + [0.0] * (size - 2)
    assert got[2 * size : 6 * size] == (first + second) * 2


def test_point_triplets_are_four_per_pixel_of_radius():
    # Aptoula (2012), section 3.2 and figure 8.
    for radius in range(1, 13):
        triplets = FlatSE.pointCouples(radius)
        assert len(triplets) == 4 * radius
        for triplet in triplets:
            offsets = {(p.x, p.y) for p in triplet.getCoords()}
            assert len(offsets) == 3 and offsets == {(-x, -y) for x, y in offsets}


def test_covariance_does_not_change_when_the_image_turns():
    # Without ties between orientations the angle would be invariant too; it has them.
    size = 7
    f = RNG.random((21, 23))
    got = texture.ExtendedMorphologicalCovariance.invoke(double_image(f), size)
    turned = texture.ExtendedMorphologicalCovariance.invoke(double_image(np.rot90(f).copy()), size)
    assert len(got) == 18 * size + 2
    np.testing.assert_allclose(turned[: -2 * size], got[: -2 * size])
