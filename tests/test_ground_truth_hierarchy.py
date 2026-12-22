"""morpha.algorithms.hierarchy compared with Higra."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference

from morpha import from_numpy
from morpha.algorithms.hierarchy import (
    AlphaTree,
    MaxTree,
    MinTree,
    TreeOfShapes,
    WatershedHierarchy,
)

hg = reference("higra")

SHAPES = [(1, 1), (1, 7), (6, 1), (5, 5), (9, 13), (16, 11)]


def images(levels):
    rng = np.random.default_rng(levels)
    for shape in SHAPES:
        for _ in range(8):
            yield rng.integers(0, levels, shape).astype(np.uint8)


def nodes(parent, altitude, leaves) -> set:
    """The internal nodes as (pixel set, altitude) pairs."""
    members = [{i} if i < leaves else set() for i in range(len(parent))]
    for n in range(len(parent) - 1):
        members[parent[n]] |= members[n]
    return {(frozenset(members[n]), float(altitude[n])) for n in range(leaves, len(parent))}


def same_tree(ours, tree, altitude):
    assert nodes(ours.parent, ours.altitude, ours.leaves) == nodes(
        np.asarray(tree.parents()), np.asarray(altitude), tree.num_leaves()
    )


def graph(f, connectivity):
    adjacency = hg.get_4_adjacency_graph if connectivity == 4 else hg.get_8_adjacency_graph
    return adjacency(f.shape)


@pytest.mark.parametrize("levels", [2, 4, 256])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_max_and_min_tree(levels, connectivity):
    for f in images(levels):
        if f.size == 1:
            continue
        g = graph(f, connectivity)
        for ours, theirs in (
            (MaxTree, hg.component_tree_max_tree),
            (MinTree, hg.component_tree_min_tree),
        ):
            same_tree(ours.invoke(from_numpy(f), connectivity), *theirs(g, f.astype(np.int64)))


@pytest.mark.parametrize("levels", [2, 5, 256])
def test_tree_of_shapes(levels):
    for f in images(levels):
        if f.size == 1:
            continue
        # Higra frames with the mean; the paper takes the median, so frame by hand.
        values = f.astype(np.float64)
        inside = np.zeros(f.shape, dtype=bool)
        inside[1:-1, 1:-1] = True
        framed = np.pad(values, 1, constant_values=np.median(values[~inside]))
        tree, altitude = hg.component_tree_tree_of_shapes_image2d(framed, padding="none")
        leaf = np.full(framed.shape, -1)
        leaf[1:-1, 1:-1] = np.arange(f.size).reshape(f.shape)
        want = set()
        for members, level in nodes(np.asarray(tree.parents()), np.asarray(altitude), framed.size):
            kept = frozenset(int(leaf.flat[i]) for i in members) - {-1}
            if kept:
                want.add((kept, level))
        ours = TreeOfShapes.invoke(from_numpy(f))
        assert nodes(ours.parent, ours.altitude, ours.leaves) == want


@pytest.mark.parametrize("levels", [3, 256])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_alpha_tree(levels, connectivity):
    for f in images(levels):
        if f.size == 1:
            continue
        g = graph(f, connectivity)
        weights = hg.weight_graph(g, f.astype(np.float64), hg.WeightFunction.L1)
        same_tree(
            AlphaTree.invoke(from_numpy(f), connectivity),
            *hg.quasi_flat_zone_hierarchy(g, weights),
        )


@pytest.mark.parametrize("levels", [3, 8, 256])
@pytest.mark.parametrize("attribute", ["area", "volume", "dynamics"])
def test_watershed_hierarchy(levels, attribute):
    theirs = getattr(hg, f"watershed_hierarchy_by_{attribute}")
    for f in images(levels):
        if f.size == 1:
            continue
        g = graph(f, 4)
        weights = hg.weight_graph(g, f.astype(np.float64), hg.WeightFunction.L1)
        same_tree(WatershedHierarchy.invoke(from_numpy(f), attribute), *theirs(g, weights))
