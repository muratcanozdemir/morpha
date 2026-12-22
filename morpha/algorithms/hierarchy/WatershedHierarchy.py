"""Hierarchical watershed (Cousty and Najman, 2011) from attribute extinction values.

References:

- Cousty and Najman (2011), https://doi.org/10.1007/978-3-642-21569-8_24
- Najman and Schmitt (1996), https://doi.org/10.1109/34.546254
"""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._build import binary_tree, differences, edges, merge_levels, pixel_array
from .ComponentTree import ComponentTree

ATTRIBUTES = ("area", "volume", "dynamics")


def _attribute(name: str, leaves: int, parent: list, level: list, children: list) -> list:
    """The attribute of every internal node of the binary partition tree."""
    size = len(level)
    area = [1] * leaves + [0] * len(children)
    for n, (a, b) in enumerate(children, leaves):
        area[n] = area[a] + area[b]
    if name == "area":
        return area

    out = [0.0] * size
    if name == "volume":
        for n, (a, b) in enumerate(children, leaves):
            out[n] = area[n] * (level[parent[n]] - level[n]) + out[a] + out[b]
        return out

    # Dynamics: the depth of a node's deepest minimum below the level where it
    # merges; the branch holding that minimum inherits the value from above.
    lowest = [0.0] * size
    deepest = [-1] * size
    for n, pair in enumerate(children, leaves):
        inner = [c for c in pair if c >= leaves]
        deepest[n] = min(inner, key=lowest.__getitem__) if inner else -1
        lowest[n] = lowest[deepest[n]] if inner else level[n]
    for n in range(size - 1, leaves - 1, -1):
        up = parent[n]
        out[n] = out[up] if up != n and deepest[up] == n else level[up] - lowest[n]
    return out


class WatershedHierarchy(Algorithm):
    """Watershed regions of a gradient, merged in order of how significant their
    basins are by ``area``, ``volume`` or ``dynamics`` (depth). The gradient is
    the difference between neighbouring pixels of ``image`` (the largest channel
    difference for colour). A node's altitude is the attribute value at which it
    forms, so ``tree.cut(a)`` keeps the basins whose attribute exceeds ``a``."""

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.attribute: str = UNSET
        self.connectivity: int = UNSET
        self.output: ComponentTree = UNSET
        self.inputFields = "input, attribute, connectivity"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.attribute not in ATTRIBUTES:
            raise GlobalException(f"attribute must be one of {ATTRIBUTES}")
        values = pixel_array(self.input, mono=False)
        leaves = values.shape[0] * values.shape[1]
        p, q = edges(values.shape[:2], self.connectivity)
        weight = differences(values, p, q)
        parent, used, children = binary_tree(leaves, p, q, weight)
        parent[-1] = len(parent) - 1
        level = [0.0] * leaves + weight[used].tolist()

        attribute = _attribute(self.attribute, leaves, parent, level, children)
        # A node at its parent's level is not yet a whole component: it takes
        # the largest value among its parts instead.
        measure = [0] * len(level)
        for n, (a, b) in enumerate(children, leaves):
            whole = level[n] != level[parent[n]] or parent[n] == n
            measure[n] = attribute[n] if whole else max(measure[a], measure[b])

        persistence = [min(measure[a], measure[b]) for a, b in children]
        saliency = weight * 0.0
        saliency[used] = persistence
        tree_parent, tree_used, _ = binary_tree(leaves, p[used], q[used], saliency[used])
        altitude = [0.0] * leaves + saliency[used][tree_used].tolist()
        tree_parent, altitude = merge_levels(leaves, tree_parent, altitude)
        self.output = ComponentTree(tree_parent, altitude, values.shape[:2], values)

    @staticmethod
    def invoke(
        image: Image | np.ndarray, attribute: str = "area", connectivity: int = 4
    ) -> ComponentTree:
        return WatershedHierarchy().preprocess(image, attribute, connectivity)
