"""References:

- Soille (2008), https://doi.org/10.1109/TPAMI.2007.70817
"""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image
from ._build import binary_tree, differences, edges, merge_levels, pixel_array
from .ComponentTree import ComponentTree


class AlphaTree(Algorithm):
    """The hierarchy of alpha-connected components: pixels are joined by paths
    whose neighbouring values differ by at most alpha (the largest channel
    difference for colour). A node's altitude is its alpha, so ``tree.cut(a)``
    is the quasi-flat-zone partition for ``a``."""

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.connectivity: int = UNSET
        self.output: ComponentTree = UNSET
        self.inputFields = "input, connectivity"
        self.outputFields = "output"

    def execute(self) -> None:
        values = pixel_array(self.input, mono=False)
        leaves = values.shape[0] * values.shape[1]
        p, q = edges(values.shape[:2], self.connectivity)
        weight = differences(values, p, q)
        parent, used, _ = binary_tree(leaves, p, q, weight)
        parent, altitude = merge_levels(leaves, parent, [0.0] * leaves + weight[used].tolist())
        self.output = ComponentTree(parent, altitude, values.shape[:2], values)

    @staticmethod
    def invoke(image: Image | np.ndarray, connectivity: int = 8) -> ComponentTree:
        return AlphaTree().preprocess(image, connectivity)
