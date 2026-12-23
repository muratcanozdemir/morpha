"""Max-tree of the vector ranks, by union-find (Najman and Couprie, 2006).

References:

- Najman and Couprie (2006), https://doi.org/10.1109/TIP.2006.877518
"""

from __future__ import annotations

from functools import cmp_to_key

import numpy as np
from ......_typing import UNSET
from ......_numerics import Point
from ......Algorithm import Algorithm
from ......GlobalException import GlobalException
from ......Image import Image
from ......util.ordering.AlgebraicOrdering import AlgebraicOrdering
from ......util.Tools import Tools
from .MaxTreeNode import MaxTreeNode


class MultivariateMaxTree(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.vo: AlgebraicOrdering = UNSET
        self.root: MaxTreeNode | None = None
        self.inputFields = "input, vo"
        self.outputFields = "root"

    def execute(self) -> None:
        if self.input.getCDim() < 2:
            raise GlobalException("Expected an image with at least two channels")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        values = [self.input.getVXYDouble(x, y) for y in range(ydim) for x in range(xdim)]

        def compare(a: int, b: int) -> int:
            return self.vo.compare(values[a], values[b])

        order = sorted(range(len(values)), key=cmp_to_key(compare))

        # Grey level of each pixel: the rank of its vector among the distinct ones.
        level = [0] * len(values)
        for previous, p in zip(order, order[1:]):
            differs = any(Tools.cmpr(a, b) != 0 for a, b in zip(values[p], values[previous]))
            level[p] = level[previous] + int(differs)

        # Union-find construction (Najman and Couprie), from the highest level down.
        parent = [-1] * len(values)
        zpar = [-1] * len(values)

        def find(p: int) -> int:
            while zpar[p] != p:
                zpar[p] = zpar[zpar[p]]
                p = zpar[p]
            return p

        for p in reversed(order):
            parent[p] = zpar[p] = p
            y, x = divmod(p, xdim)
            for n in Tools.N:
                if 0 <= x + n.x < xdim and 0 <= y + n.y < ydim:
                    q = p + n.x + n.y * xdim
                    if zpar[q] != -1:
                        r = find(q)
                        if r != p:
                            zpar[r] = parent[r] = p

        # One node per flat component, parents before children.
        nodes: dict[int, MaxTreeNode] = {}
        for p in order:
            q = parent[p]
            if level[parent[q]] == level[q]:
                parent[p] = q = parent[q]
            if q == p or level[q] != level[p]:
                node = nodes[p] = MaxTreeNode(level[p], values[p])
                if q == p:
                    self.root = node
                else:
                    node.parent = nodes[q]
                    node.parent.children.append(node)
        for p in order:
            node = nodes[p] if p in nodes else nodes[parent[p]]
            node.pixels.append(Point(p % xdim, p // xdim))

    @staticmethod
    def invoke(image: Image | np.ndarray, vo: AlgebraicOrdering) -> MaxTreeNode:
        return MultivariateMaxTree().preprocess(image, vo)

    @staticmethod
    def tree2Image(root: MaxTreeNode | None, like: Image) -> Image:
        """The tree's values as an image of the same type and size as ``like``."""
        img = like.newInstance(False)
        stack = [] if root is None else [root]
        while stack:
            node = stack.pop()
            for p in node.pixels:
                img.setVXYDouble(p.x, p.y, node.value)
            stack.extend(node.children)
        return img
