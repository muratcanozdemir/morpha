"""Adaptive, path, floating and attribute filters, compared with NetworkX, SciPy, scikit-image
and Higra."""

from __future__ import annotations

import random

import numpy as np
import pytest
from _ground_truth import reference
from _images import bools, byte_image, double_image, doubles, mask_image, pixels

from morpha import GlobalException, Point
from morpha._numerics import Point2D
from morpha.algorithms.mm import gray, multi
from morpha.algorithms.mm.binary.path.BPathOpening import BPathOpening
from morpha.algorithms.mm.gray import adaptive
from morpha.algorithms.mm.gray import connected as gcon
from morpha.algorithms.mm.gray.floating.GFloatingClosing import GFloatingClosing
from morpha.algorithms.mm.gray.floating.GFloatingOpening import GFloatingOpening
from morpha.algorithms.mm.gray.path.GPathOpening import GPathOpening
from morpha.algorithms.mm.gray.geo.FastGrayReconstruction import FastGrayReconstruction
from morpha.algorithms.noise import SaltAndPepper
from morpha.algorithms.mm.gray.connected.attribute.Area import Area
from morpha.algorithms.mm.multi import connected as mcon
from morpha.algorithms.mm.multi.connected.attribute.MultiArea import MultiArea
from morpha.algorithms.mm.multi.connected.maxtree.MultivariateMaxTree import MultivariateMaxTree
from morpha.util.ordering import Lexico
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE

ndi = reference("scipy.ndimage")
morphology = reference("skimage.morphology")
nx = reference("networkx")

RNG = np.random.default_rng(71)
SQUARE = np.ones((3, 3), dtype=bool)


def smooth(shape=(11, 13), levels=12) -> np.ndarray:
    f = ndi.gaussian_filter(RNG.random(shape), 1.0)
    return (np.round((f - f.min()) / np.ptp(f) * levels) * (240 // levels)).astype(np.uint8)


def random_elements(shape) -> tuple[list, np.ndarray]:
    """An asymmetric element per pixel, as morpha takes them and as footprints ``fp[y, x]``."""
    ydim, xdim = shape
    footprints = np.zeros((ydim, xdim, 5, 5), dtype=bool)
    footprints[...] = RNG.random(footprints.shape) < 0.2
    footprints[:, :, 2, 2] = True
    elements = []
    for x in range(xdim):
        column = []
        for y in range(ydim):
            se = FlatSE(5, 5, Point(2, 2))
            se.setBooleanArray(footprints[y, x].ravel())
            column.append(se)
        elements.append(column)
    return elements, footprints


def test_adaptive_morphology_is_the_adjoint_pair_of_its_elements():
    f = smooth()
    elements, footprints = random_elements(f.shape)
    padded = np.pad(f.astype(int), 2, constant_values=-1)
    lowest = np.empty_like(f, dtype=int)
    highest = np.zeros_like(f, dtype=int)
    for y, x in np.ndindex(f.shape):
        window = padded[y : y + 5, x : x + 5]
        inside = footprints[y, x] & (window >= 0)
        lowest[y, x] = window[inside].min()
        for v, u in zip(*np.nonzero(inside)):
            target = y + v - 2, x + u - 2
            highest[target] = max(highest[target], f[y, x])
    image = byte_image(f)
    assert np.array_equal(pixels(adaptive.AErosion.invoke(image, elements)), lowest)
    assert np.array_equal(pixels(adaptive.ADilation.invoke(image, elements)), highest)
    opened = adaptive.AOpening.invoke(image, elements)
    closed = adaptive.AClosing.invoke(image, elements)
    assert np.all(pixels(opened) <= f) and np.all(pixels(closed) >= f)
    assert np.array_equal(pixels(adaptive.AOpening.invoke(opened, elements)), pixels(opened))
    assert np.array_equal(pixels(adaptive.AClosing.invoke(closed, elements)), pixels(closed))


def test_uniform_adaptive_elements_give_flat_morphology():
    f = byte_image(smooth())
    se = FlatSE(3, 3, Point(1, 1))
    se.setBooleanArray(np.array([0, 0, 0, 0, 1, 1, 0, 1, 0], dtype=bool))
    elements = [[se] * f.getYDim() for _ in range(f.getXDim())]
    for ours, flat in [(adaptive.AErosion, gray.GErosion), (adaptive.ADilation, gray.GDilation)]:
        assert np.array_equal(pixels(ours.invoke(f, elements)), pixels(flat.invoke(f, se)))


@pytest.mark.parametrize("size", [2, 5, 8])
def test_amoebas_are_the_shortest_path_balls_of_networkx(size):
    f = smooth((9, 10)).astype(int)
    graph = nx.Graph()
    for y, x in np.ndindex(f.shape):
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            if 0 <= y + dy < f.shape[0] and 0 <= x + dx < f.shape[1]:
                cost = 1 + 0.25 * abs(f[y, x] - f[y + dy, x + dx])
                graph.add_edge((y, x), (y + dy, x + dx), weight=float(cost))
    elements = adaptive.ComputeSEs.invoke(byte_image(f), size)
    for y, x in np.ndindex(f.shape):
        ball = nx.single_source_dijkstra_path_length(graph, (y, x), cutoff=size)
        got = {(y + p.y, x + p.x) for p in elements[x][y].getCoords()}
        assert got == set(ball)


def longest_paths(mask: np.ndarray) -> np.ndarray:
    """Pixels on the longest path through each foreground pixel, over the four orientations."""
    best = np.zeros(mask.shape, dtype=int)
    for steps in [
        [(1, -1), (1, 0), (1, 1)],
        [(-1, 1), (0, 1), (1, 1)],
        [(1, 0), (1, -1), (0, -1)],
        [(1, 0), (1, 1), (0, 1)],
    ]:
        graph = nx.DiGraph()
        graph.add_nodes_from(zip(*np.nonzero(mask)))
        for y, x in graph.nodes:
            for dy, dx in steps:
                if (y + dy, x + dx) in graph.nodes:
                    graph.add_edge((y, x), (y + dy, x + dx))
        order = list(nx.topological_sort(graph))
        before, after = {}, {}
        for node in order:
            before[node] = 1 + max((before[p] for p in graph.predecessors(node)), default=0)
        for node in reversed(order):
            after[node] = 1 + max((after[p] for p in graph.successors(node)), default=0)
        for node in order:
            best[node] = max(best[node], before[node] + after[node] - 1)
    return best


@pytest.mark.parametrize("length", [1, 3, 6])
def test_path_openings_keep_the_long_paths_of_networkx(length):
    mask = RNG.random((10, 12)) < 0.6
    got = BPathOpening.invoke(mask_image(mask), length)
    assert np.array_equal(bools(got), mask & (longest_paths(mask) >= length))

    f = smooth((8, 9), levels=5)
    want = np.zeros(f.shape, dtype=int)
    for level in np.unique(f):
        mask = f >= level
        want[mask & (longest_paths(mask) >= length)] = level
    assert np.array_equal(pixels(GPathOpening.invoke(byte_image(f), length)), want)


def test_gray_path_opening_does_not_clip():
    with pytest.raises(GlobalException):
        GPathOpening.invoke(double_image(np.full((3, 4), 2.0)), 2)


@pytest.mark.parametrize("offset", [(1.0, 0.0), (0.25, -1.5), (-0.75, 0.5)])
def test_floating_openings_and_closings_sample_bilinearly(offset):
    f = smooth() / 255.0
    se = FloatingFlatSE()
    se.center = Point2D(0.0, 0.0)
    se.coords = [Point2D(0.0, 0.0), Point2D(*offset)]

    def shifted(a, sign, outside):
        y, x = np.indices(a.shape, dtype=float)
        x, y = x + sign * offset[0], y + sign * offset[1]
        inside = (x >= 0) & (x <= a.shape[1] - 1) & (y >= 0) & (y <= a.shape[0] - 1)
        values = ndi.map_coordinates(a, [y, x], order=1, mode="nearest")
        return np.where(inside, values, outside)

    def erode(a):
        return np.minimum(a, shifted(a, 1, np.inf))

    def dilate(a):
        return np.maximum(a, shifted(a, -1, -np.inf))

    image = double_image(f)
    np.testing.assert_allclose(
        doubles(GFloatingOpening.invoke(image, se)), dilate(erode(f)), atol=1e-12
    )
    np.testing.assert_allclose(
        doubles(GFloatingClosing.invoke(image, se)), erode(dilate(f)), atol=1e-12
    )


@pytest.mark.parametrize("threshold", [2, 7, 30])
def test_channel_attribute_filters_are_area_openings(threshold):
    f = smooth()
    colour = np.stack([smooth(), f, smooth()], axis=2)
    image = byte_image(colour)
    opened = morphology.area_opening(f, threshold, connectivity=2)
    closed = morphology.area_closing(f, threshold, connectivity=2)
    criterion = Area(threshold)
    for algorithm, want in [
        (gcon.GMaxTreeIncrMultiAttrOpening, opened),
        (gcon.GMaxTreeIncrMultiAttrClosing, closed),
        # Area increases up the tree, so the max rule prunes the same nodes.
        (gcon.GMaxTreeNonIncrMultiAttrOpening, opened),
        (gcon.GMaxTreeNonIncrMultiAttrClosing, closed),
    ]:
        assert np.array_equal(pixels(algorithm.invoke(image, 1, criterion)), want), algorithm


def lexicographic_ranks(colour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, ranks = np.unique(colour.reshape(-1, colour.shape[2]), axis=0, return_inverse=True)
    return values, ranks.reshape(colour.shape[:2])


@pytest.mark.parametrize("threshold", [3, 12])
def test_vector_attribute_filters_filter_the_ranks(threshold):
    colour = np.stack([smooth(levels=3), smooth(levels=3), smooth(levels=3)], axis=2)
    values, ranks = lexicographic_ranks(colour)
    image, order = byte_image(colour), Lexico()
    for algorithm, operator in [
        (mcon.MMaxTreeNonIncrAttrOpening, morphology.area_opening),
        (mcon.MMaxTreeNonIncrAttrClosing, morphology.area_closing),
    ]:
        want = values[operator(ranks, threshold, connectivity=2)]
        got = algorithm.invoke(image, MultiArea(threshold), order)
        assert np.array_equal(pixels(got), want), algorithm


def test_multivariate_max_tree_has_the_nodes_of_higra():
    hg = reference("higra")
    colour = np.stack([smooth(levels=3), smooth(levels=3)], axis=2)
    _, ranks = lexicographic_ranks(colour)
    graph = hg.get_8_adjacency_graph(ranks.shape)
    tree, altitudes = hg.component_tree_max_tree(graph, ranks)
    components = {i: {i} for i in range(tree.num_leaves())}
    want = set()
    for node in tree.leaves_to_root_iterator():
        components.setdefault(node, set())
        if node >= tree.num_leaves():
            want.add((frozenset(components[node]), int(altitudes[node])))
        if node != tree.root():
            components.setdefault(tree.parent(node), set()).update(components[node])

    root = MultivariateMaxTree.invoke(byte_image(colour), Lexico())
    got = set()

    def collect(node) -> set:
        members = {p.x + ranks.shape[1] * p.y for p in node.pixels}
        for child in node.children:
            members |= collect(child)
        first = node.pixels[0]
        got.add((frozenset(members), int(ranks[first.y, first.x])))
        return members

    collect(root)
    assert got == want


def test_vector_levelling_of_one_channel_order_is_the_gray_levelling():
    f, marker = smooth(), smooth()
    for lambda_ in (0, 9, 40):
        want = gray.GLambdaLeveling.invoke(f, marker, FlatSE.square(3), lambda_)
        got = multi.MLambdaLeveling.invoke(
            byte_image(f), byte_image(marker), FlatSE.square(3), Lexico(), lambda_
        )
        assert np.array_equal(pixels(got), want)


def test_levelling_below_the_image_is_the_reconstruction_of_scikit_image():
    f = smooth()
    marker = np.minimum(f, smooth())
    want = morphology.reconstruction(marker, f, "dilation", SQUARE)
    got = gray.GLambdaLeveling.invoke(f, marker, FlatSE.square(3), 0)
    assert np.array_equal(got, want.astype(int))


@pytest.mark.parametrize("connectivity", [4, 8])
def test_fast_reconstruction_is_that_of_scikit_image(connectivity):
    f, marker = smooth(), smooth()
    footprint = SQUARE if connectivity == 8 else ndi.generate_binary_structure(2, 1)
    want = morphology.reconstruction(np.minimum(marker, f), f, "dilation", footprint)
    got = FastGrayReconstruction.invoke(byte_image(marker), byte_image(f), connectivity, False)
    assert np.array_equal(pixels(got), want.astype(int))


def test_salt_and_pepper_noise_has_the_rates_of_scikit_image():
    util = reference("skimage.util")
    f = np.full((200, 200), 0.5)
    random.seed(3)
    ours = doubles(SaltAndPepper.invoke(double_image(f), 0.3))
    theirs = util.random_noise(f, mode="s&p", amount=0.3, rng=3)
    for value in (0.0, 0.5, 1.0):
        assert abs((ours == value).mean() - (theirs == value).mean()) < 0.01
