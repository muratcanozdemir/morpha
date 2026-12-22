"""Operators of Breen and Jones, Vincent, Soille, Ramer and Douglas-Peucker compared with
Higra's own implementations of them."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, ints, mask_image, pixels, same_partition
from test_ground_truth_higra import constrained_labels, marginal

from morpha.algorithms.hierarchy import OmegaTree
from morpha.algorithms.mm.gray.connected.attribute.Sdev import Sdev
from morpha.algorithms.mm.gray.connected.GAreaClosing import GAreaClosing
from morpha.algorithms.mm.gray.connected.GAreaOpening import GAreaOpening
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrOpening import (
    GMaxTreeNonIncrAttrOpening as Opening,
)
from morpha.algorithms.texture.AreaGranulometry import AreaGranulometry

hg = reference("higra")
# The package exports the class under the module's name.
dominant = importlib.import_module("morpha.algorithms.shape.DominantPointsDetection")


def noise(seed: int, shape=(16, 21), levels=6) -> np.ndarray:
    return (np.random.default_rng(seed).integers(0, levels, shape) * (255 // levels)).astype(
        np.uint8
    )


def area_open(f: np.ndarray, area: int) -> np.ndarray:
    graph = hg.get_8_adjacency_graph(f.shape)
    tree, altitudes = hg.component_tree_max_tree(graph, f.astype(np.int64))
    small = hg.attribute_area(tree) < area
    return np.asarray(hg.reconstruct_leaf_data(tree, altitudes, small)).reshape(f.shape)


def area_close(f: np.ndarray, area: int) -> np.ndarray:
    return 255 - area_open(255 - f, area)


@pytest.mark.parametrize("area", [1, 2, 7, 30, 336])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_area_opening_and_closing(area, seed):
    f = noise(seed)
    assert np.array_equal(pixels(GAreaOpening.invoke(byte_image(f), area)), area_open(f, area))
    assert np.array_equal(pixels(GAreaClosing.invoke(byte_image(f), area)), area_close(f, area))


def test_area_granulometry_is_the_volume_of_area_filters():
    f = noise(3)
    openings = [area_open(f, 4 * i).sum() / f.sum() for i in range(1, 6)]
    closings = [area_close(f, 4 * i).sum() / f.sum() for i in range(1, 6)]
    got = AreaGranulometry.invoke(byte_image(f), 5, 4, 0)
    np.testing.assert_allclose(got, openings + closings, rtol=1e-12)


# hg.constrained_connectivity_hierarchy_alpha_omega is not used: its root keeps the alpha
# altitude whatever its range is (a ramp 0, 10, ..., 60 cut at 30 comes back whole), and it
# drops some inner components too. The components are cut from Higra's alpha-tree instead.
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_omega_tree_cuts_are_the_alpha_omega_components(seed):
    f = noise(seed)
    ours = OmegaTree.invoke(byte_image(f), 8)
    for omega in range(int(np.ptp(f)) + 1):
        want = constrained_labels(f.astype(np.int64), omega, omega, marginal)
        assert same_partition(ints(ours.cut(omega)), want), omega


@pytest.mark.parametrize("rule", [Opening.DIRECT, Opening.SUBTRACTIVE, Opening.MIN, Opening.MAX])
def test_attribute_filtering_keeps_the_root(rule):
    f = np.full((5, 5), 100, dtype=np.uint8)
    f[2, 2] = 110
    graph = hg.get_8_adjacency_graph(f.shape)
    tree, altitudes = hg.component_tree_max_tree(graph, f.astype(np.int64))
    # Every node, the root included, has a standard deviation below 20.
    want = hg.reconstruct_leaf_data(tree, altitudes, np.ones(tree.num_vertices(), dtype=bool))
    got = pixels(Opening.invoke(byte_image(f), Sdev(20), rule))
    assert np.array_equal(got, np.asarray(want).reshape(f.shape))


@pytest.mark.parametrize("epsilon", [0.6, 1.0, 2.5, 6.0])
@pytest.mark.parametrize("seed", [0, 1, 3, 4])
def test_dominant_points_are_ramer_douglas_peucker(monkeypatch, epsilon, seed):
    # Higra only simplifies contours it has traced itself, so both sides get the open
    # boundary between an upper and a lower region. Its far end is the point farthest
    # from its start, where DominantPointsDetection splits a closed curve.
    height, width = 40, 60
    columns = np.arange(width)
    edge = 4 + columns // 3 + np.random.default_rng(seed).integers(0, 8, width)
    labels = (np.arange(height)[:, None] >= edge[None, :]).astype(np.int64)
    graph = hg.get_4_adjacency_graph(labels.shape)
    cut = hg.weight_graph(graph, labels, hg.WeightFunction.L1)
    contour = hg.fit_contour_2d(graph, labels.shape, cut)
    assert len(contour) == 1 and len(contour[0]) == 1
    # Higra's views do not keep their owners alive, so each level is held in a name.
    polyline = contour[0]
    segment = polyline[0]
    # Contour elements lie between pixels; doubled, their coordinates are integers.
    points = [(int(2 * x), int(2 * y)) for _, (y, x) in list(segment)]
    # Of equally distant points Higra keeps the last and DominantPointsDetection the
    # first, so the line is handed over backwards.
    backwards = points[::-1]
    assert (
        np.argmax([np.hypot(x - backwards[0][0], y - backwards[0][1]) for x, y in backwards])
        == len(points) - 1
    )
    contour.subdivide(epsilon, False, 0)
    polyline = contour[0]
    want = set()
    for i in range(len(polyline)):
        segment = polyline[i]
        for _, (y, x) in (segment[0], segment[len(segment) - 1]):
            want.add((int(2 * x), int(2 * y)))
    monkeypatch.setattr(dominant, "boundary", lambda _: backwards)
    found = dominant.DominantPointsDetection.invoke(mask_image(labels > 0), 2 * epsilon)
    assert {(p.x, p.y) for p in found} == want
