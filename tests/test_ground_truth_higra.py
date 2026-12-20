"""Component trees and constrained-connectivity hierarchies compared with Higra.

Higra builds the hierarchy and computes the attributes; where it has no ready-made
operator (filtering rules, range-constrained cuts) the rule is applied here to its tree.
"""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image, ints, mask_image, pixels, same_partition

from morpha.algorithms.flatzones.angular.AngularQFZ import AngularQFZ
from morpha.algorithms.flatzones.color.ColorFZRGB import ColorFZRGB
from morpha.algorithms.flatzones.color.ColorQFZRGBMarginal import ColorQFZRGBMarginal
from morpha.algorithms.flatzones.color.ColorQFZRGBMarginalFromMarkers import (
    ColorQFZRGBMarginalFromMarkers,
)
from morpha.algorithms.flatzones.gray.GrayQFZ import GrayQFZ
from morpha.algorithms.flatzones.gray.GrayQFZLocalRanges import GrayQFZLocalRanges
from morpha.algorithms.flatzones.multi.QFZMultiMarginal import QFZMultiMarginal
from morpha.algorithms.mm.gray.connected.attribute.Area import Area
from morpha.algorithms.mm.gray.connected.attribute.Attribute import Attribute
from morpha.algorithms.mm.gray.connected.attribute.Diagonal import Diagonal
from morpha.algorithms.mm.gray.connected.attribute.Sdev import Sdev
from morpha.algorithms.mm.gray.connected.attribute.Volume import Volume
from morpha.algorithms.mm.gray.connected.GMaxTreeIncrAttrClosing import GMaxTreeIncrAttrClosing
from morpha.algorithms.mm.gray.connected.GMaxTreeIncrAttrOpening import GMaxTreeIncrAttrOpening
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrClosing import (
    GMaxTreeNonIncrAttrClosing,
)
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrAttrOpening import (
    GMaxTreeNonIncrAttrOpening as Opening,
)
from morpha.algorithms.mm.multi.connected.attribute.MultiArea import MultiArea
from morpha.algorithms.mm.multi.connected.MMaxTreeIncrAttrClosing import MMaxTreeIncrAttrClosing
from morpha.algorithms.mm.multi.connected.MMaxTreeIncrAttrOpening import MMaxTreeIncrAttrOpening
from morpha.algorithms.mm.multi.connected.MMaxTreeNonIncrAttrOpening import (
    MMaxTreeNonIncrAttrOpening,
)
from morpha.util.ordering.Lexico import Lexico

hg = reference("higra")

RNG = np.random.default_rng(23)


def smooth(shape=(16, 21), levels=9) -> np.ndarray:
    f = RNG.random(shape)
    f = (f + np.roll(f, 1, 0) + np.roll(f, 1, 1) + np.roll(f, (1, 1), (0, 1))) / 4
    return (np.floor((f - f.min()) / np.ptp(f) * (levels - 1)) * 25).astype(np.uint8)


# -- component trees ----------------------------------------------------------


class Tree:
    """Higra's 8-connected max-tree with the pixels of every node."""

    def __init__(self, f: np.ndarray):
        self.f = f
        graph = hg.get_8_adjacency_graph(f.shape)
        self.tree, alt = hg.component_tree_max_tree(graph, f.astype(np.int64))
        self.alt = np.asarray(alt)
        self.parent = np.asarray(self.tree.parents())
        self.leaves = self.tree.num_leaves()
        self.root = self.tree.num_vertices() - 1
        # Higra numbers children before their parents.
        self.members = [[i] if i < self.leaves else [] for i in range(self.root + 1)]
        for n in range(self.root):
            self.members[self.parent[n]].extend(self.members[n])

    def fails(self, criterion) -> np.ndarray:
        """Nodes (leaves excepted: they repeat their parent's level) failing ``criterion``."""
        out = np.zeros(self.root + 1, dtype=bool)
        for n in range(self.leaves, self.root + 1):
            out[n] = not criterion(np.array(self.members[n]))
        return out

    def filtered(self, failed: np.ndarray, rule: int) -> np.ndarray:
        removed = failed.copy()
        nodes = range(self.leaves, self.root)
        if rule == Opening.MIN:
            for n in reversed(nodes):
                removed[n] |= removed[self.parent[n]]
        elif rule == Opening.MAX:
            survives = ~failed
            for n in nodes:
                survives[self.parent[n]] |= survives[n]
            removed[self.leaves :] = ~survives[self.leaves :]
        level = self.alt.copy()
        for n in reversed(nodes):
            p = self.parent[n]
            if removed[n]:
                level[n] = level[p]
            elif rule == Opening.SUBTRACTIVE:
                level[n] = level[p] + self.alt[n] - self.alt[p]
        return level[self.parent[: self.leaves]].reshape(self.f.shape)


def predicates(f: np.ndarray):
    """(morpha attribute, the same predicate on flat pixel indices)."""
    flat = f.ravel().astype(float)
    ys, xs = np.unravel_index(np.arange(f.size), f.shape)

    def diagonal(p):
        return int(np.hypot(np.ptp(xs[p]), np.ptp(ys[p])))

    return {
        "area": (Area(12), lambda p: p.size >= 12),
        "volume": (Volume(1500), lambda p: flat[p].sum() >= 1500),
        "diagonal": (Diagonal(6), lambda p: diagonal(p) >= 6),
        "sdev": (Sdev(20), lambda p: flat[p].std() >= 20),
    }


@pytest.mark.parametrize("name", ["area", "volume", "diagonal"])
def test_increasing_attribute_opening_and_closing(name):
    f = smooth()
    attribute, criterion = predicates(f)[name]
    tree = Tree(f)
    want = tree.filtered(tree.fails(criterion), Opening.DIRECT)
    assert np.array_equal(pixels(GMaxTreeIncrAttrOpening.invoke(byte_image(f), attribute)), want)
    dual = Tree(255 - f)
    want = 255 - dual.filtered(dual.fails(predicates(255 - f)[name][1]), Opening.DIRECT)
    assert np.array_equal(pixels(GMaxTreeIncrAttrClosing.invoke(byte_image(f), attribute)), want)


def test_area_attribute_matches_higra():
    tree = Tree(smooth())
    areas = [len(m) for m in tree.members]
    assert np.array_equal(hg.attribute_area(tree.tree), areas)


class AreaNotMultipleOfThree(Attribute):
    """A deliberately non-increasing criterion."""

    def test(self, pixels, img) -> bool:
        return len(pixels) % 3 != 0 or len(pixels) == img.getXDim() * img.getYDim()


@pytest.mark.parametrize("rule", [Opening.DIRECT, Opening.SUBTRACTIVE, Opening.MIN, Opening.MAX])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_non_increasing_filtering_rules(rule, seed):
    f = smooth()
    size = f.size

    def criterion(p):
        return p.size % 3 != 0 or p.size == size

    tree = Tree(f)
    got = pixels(Opening.invoke(byte_image(f), AreaNotMultipleOfThree(), rule))
    assert np.array_equal(got, tree.filtered(tree.fails(criterion), rule))
    dual = Tree(255 - f)
    got = pixels(GMaxTreeNonIncrAttrClosing.invoke(byte_image(f), AreaNotMultipleOfThree(), rule))
    assert np.array_equal(got, 255 - dual.filtered(dual.fails(criterion), rule))


@pytest.mark.parametrize("area", [3, 10, 40])
def test_vector_max_tree_is_the_max_tree_of_the_ranks(area):
    colours = RNG.integers(0, 256, (9, 3))
    f = colours[smooth() // 25]
    unique, ranks = np.unique(f.reshape(-1, 3), axis=0, return_inverse=True)
    ranks = ranks.reshape(f.shape[:2])
    img = byte_image(f)

    def opening(values):
        tree = Tree(values)
        return tree.filtered(tree.fails(lambda p: p.size >= area), Opening.DIRECT)

    got = pixels(MMaxTreeIncrAttrOpening.invoke(img, MultiArea(area), Lexico()))
    assert np.array_equal(got, unique[opening(ranks)])
    got = pixels(MMaxTreeIncrAttrClosing.invoke(img, MultiArea(area), Lexico()))
    top = len(unique) - 1
    assert np.array_equal(got, unique[top - opening(top - ranks)])
    for rule in (Opening.DIRECT, Opening.MIN, Opening.MAX):
        tree = Tree(ranks)
        want = tree.filtered(tree.fails(lambda p: p.size % 3 != 0 or p.size == ranks.size), rule)

        class Criterion(MultiArea):
            def test(self, pixels, img) -> bool:
                return len(pixels) % 3 != 0 or len(pixels) == ranks.size

        got = pixels(MMaxTreeNonIncrAttrOpening.invoke(img, Criterion(0), Lexico(), rule))
        assert np.array_equal(got, unique[want])


# -- constrained connectivity -------------------------------------------------


def constrained_labels(values: np.ndarray, alpha: float, omega: float, dissimilarity) -> np.ndarray:
    """Cut Higra's alpha-tree at the largest nodes of altitude <= alpha and range <= omega."""
    shape = values.shape[:2]
    graph = hg.get_8_adjacency_graph(shape)
    flat = values.reshape(shape[0] * shape[1], -1)
    sources, targets = graph.edge_list()
    weights = dissimilarity(flat[sources], flat[targets])
    tree, altitudes = hg.quasi_flat_zone_hierarchy(graph, weights)
    highest = hg.accumulate_sequential(tree, flat, hg.Accumulators.max)
    lowest = hg.accumulate_sequential(tree, flat, hg.Accumulators.min)
    spread = (np.asarray(highest) - np.asarray(lowest)).reshape(tree.num_vertices(), -1).max(axis=1)
    ok = (np.asarray(altitudes) <= alpha) & (spread <= omega)
    parent = np.asarray(tree.parents())
    zone = np.arange(tree.num_vertices())
    for n in range(tree.num_vertices() - 2, -1, -1):
        if ok[parent[n]]:
            zone[n] = zone[parent[n]]
    return zone[: flat.shape[0]].reshape(shape)


def marginal(a, b):
    return np.abs(a - b).max(axis=-1)


@pytest.mark.parametrize("alpha,omega", [(0, 0), (25, 50), (25, 25), (60, 255), (255, 40)])
def test_grey_alpha_omega_zones(alpha, omega):
    f = smooth()
    want = constrained_labels(f.astype(np.int64), alpha, omega, marginal)
    got = ints(GrayQFZ.invoke(byte_image(f), alpha, omega))
    assert same_partition(got, want)
    levels = pixels(GrayQFZLocalRanges.invoke(byte_image(f), min(alpha, 254), min(omega, 254)))
    # The reported level is one at which the pixel's zone is already complete.
    for level in np.unique(levels):
        at_level = constrained_labels(f.astype(np.int64), level, min(omega, 254), marginal)
        here = levels == level
        for label in np.unique(got[here]):
            zone = got == label
            assert np.unique(at_level[zone]).size == 1


@pytest.mark.parametrize("alpha,omega", [(20, 60), (90, 120)])
@pytest.mark.parametrize("algorithm", [ColorQFZRGBMarginal, QFZMultiMarginal])
def test_colour_alpha_omega_zones(algorithm, alpha, omega):
    f = np.stack([smooth(), smooth(), smooth()], axis=-1)
    want = constrained_labels(f.astype(np.int64), alpha, omega, marginal)
    assert same_partition(ints(algorithm.invoke(byte_image(f), alpha, omega)), want)


def test_colour_zones_from_markers():
    f = np.stack([smooth(), smooth(), smooth()], axis=-1)
    markers = RNG.random(f.shape[:2]) < 0.03
    want = constrained_labels(f.astype(np.int64), 40, 80, marginal)
    got = ints(ColorQFZRGBMarginalFromMarkers.invoke(byte_image(f), 40, 80, mask_image(markers)))
    kept = np.isin(want, want[markers])
    assert np.array_equal(got > 0, kept)
    assert same_partition(got[kept], want[kept])


def test_colour_flat_zones():
    f = np.stack([smooth(levels=3), smooth(levels=3), smooth(levels=2)], axis=-1)
    want = constrained_labels(f.astype(np.int64), 0, 0, marginal)
    assert same_partition(ints(ColorFZRGB.invoke(byte_image(f))), want)


def test_angular_zones_with_a_free_range_are_quasi_flat_zones():
    hues = RNG.random((11, 13))

    def circular(a, b):
        d = np.abs(a - b)[..., 0]
        return np.minimum(d, 1 - d)

    for alpha in (0.05, 0.12):
        # No two hues are more than half a turn apart, so omega = 0.6 never binds.
        want = constrained_labels(hues, alpha, np.inf, circular)
        assert same_partition(ints(AngularQFZ.invoke(double_image(hues), alpha, 0.6)), want)
