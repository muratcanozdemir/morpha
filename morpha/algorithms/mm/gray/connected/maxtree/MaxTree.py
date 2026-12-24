"""Max-tree construction by flooding (Salembier, Oliveras and Garrido).

References:

- Salembier, Oliveras and Garrido (1998), https://doi.org/10.1109/83.663500
"""

from __future__ import annotations

import numpy as np

from typing import cast
from ......_typing import UNSET
from ......_validate import requireByteRange
from ......_numerics import Point, trunc_div, trunc_mod
from ......Algorithm import Algorithm
from ......GlobalException import GlobalException
from ......Image import Image
from ......IntegerImage import IntegerImage
from ......util.HierarchicalQueue import HierarchicalQueue
from ......util.Tools import Tools
from .Node import Node

# Deprecated: nothing here reads these constants; use your own.
NOT_ANALYZED = -1
IN_THE_QUEUE = -2
GRAY_LEVELS = 256


class MaxTree(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.root: Node | None = None
        self.inputFields = "input"
        self.outputFields = "root"

        self._queue: HierarchicalQueue = UNSET
        self._nodes: list[list[Node]] = UNSET
        self._S: list[Point] = []
        self._levroot: list[Point] = []
        self._parent: Image = UNSET
        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        requireByteRange(self.input)
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        # None marks a level with no root and a pixel with no node
        self._levroot = cast("list[Point]", [None] * GRAY_LEVELS)

        self._parent = IntegerImage(self.input, False)
        self._parent.fill(-1)

        self._S = []

        self._nodes = cast("list[list[Node]]", [[None] * self.xdim for _ in range(self.ydim)])

        self._queue = HierarchicalQueue(GRAY_LEVELS)

        pMin = self.input.getXYCMinimum(0)

        lMin = self.input.getXYByte(pMin.x, pMin.y)
        self._queue.add(pMin, lMin)

        self._levroot[lMin] = pMin
        if self._flood(lMin, pMin) != -1:
            raise GlobalException("Flooding did not reach the root of the tree")

        for y in range(self.ydim):
            for x in range(self.xdim):
                p = self._parent.getXYInt(x, y)

                _x = trunc_mod(p, self.xdim)
                _y = trunc_div(p, self.xdim)

                n = self._nodes[y][x]

                n.pixels.append(Point(x, y))
                if y != _y or x != _x:
                    n.parent = self._nodes[_y][_x]
                    if n.level > self._nodes[_y][_x].level:
                        self._nodes[_y][_x].children.append(n)

        last = self._S[-1]
        self._nodes[last.y][last.x].parent = None
        self.root = self._nodes[last.y][last.x]

        for i in range(len(self._S) - 1, -1, -1):
            r = self._S[i]

            node = self._nodes[r.y][r.x]
            q = node.parent
            if q is not None and q.level == node.level:
                q.pixels.extend(node.pixels)
                q.children.extend(node.children)

                self._nodes[r.y][r.x] = UNSET

        for i in range(len(self._S) - 1):
            r = self._S[i]

            node = self._nodes[r.y][r.x]
            if node is not None:
                q = cast(Node, node.parent)
                q.pixels.extend(node.pixels)

    def _flood(self, lambda_: int, r: Point) -> int:
        while not self._queue.isEmpty(lambda_):
            p = self._queue.get(lambda_)

            self._parent.setXYInt(p.x, p.y, r.y * self.xdim + r.x)
            if self._nodes[p.y][p.x] is None:
                self._nodes[p.y][p.x] = Node(self.input.getXYByte(p.x, p.y))

            if p != r:
                self._S.append(p)

            for n in Tools.N:
                _x = p.x + n.x
                _y = p.y + n.y
                if 0 <= _x < self.xdim and 0 <= _y < self.ydim:
                    if self._parent.getXYInt(_x, _y) == -1:
                        pt = Point(_x, _y)

                        l = self.input.getXYByte(pt.x, pt.y)
                        if self._levroot[l] is None:
                            self._levroot[l] = pt
                        self._queue.add(pt, l)

                        self._parent.setXYInt(pt.x, pt.y, -2)
                        while l > lambda_:
                            l = self._flood(l, self._levroot[l])

        self._levroot[lambda_] = UNSET

        lpar = lambda_ - 1
        while lpar >= 0 and self._levroot[lpar] is None:
            lpar -= 1

        if lpar != -1:
            self._parent.setXYInt(
                r.x, r.y, self._levroot[lpar].y * self.xdim + self._levroot[lpar].x
            )

        self._S.append(r)
        if self._nodes[r.y][r.x] is None:
            self._nodes[r.y][r.x] = Node(self.input.getXYByte(r.x, r.y))

        return lpar

    # ------------------------------------------------------------------
    @staticmethod
    def tree2Image(root: Node, like: Image) -> Image:
        """The levels of the tree as a single-channel image of the type of ``like``."""
        xdim, ydim = like.getXDim(), like.getYDim()
        # A node's pixels include its subtree's, so children are written after it.
        values = [0] * (xdim * ydim)
        stack = [] if root is None else [root]
        while stack:
            node = stack.pop()
            level = node.level
            for p in node.pixels:
                values[p.x + xdim * p.y] = level
            stack.extend(reversed(node.children))
        img = like.newInstance(xdim, ydim, 1)
        img.setByteArray(np.array(values, dtype=np.int64))
        return img

    @staticmethod
    def invoke(image: Image | np.ndarray) -> Node:
        return MaxTree().preprocess(image)
