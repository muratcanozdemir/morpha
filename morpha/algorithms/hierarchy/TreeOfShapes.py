"""Quasi-linear construction of Geraud, Carlinet, Crozet and Najman (2013): interpolate on a
grid twice as fine, order the points from the border inwards, then merge in reverse order.

References:

- Monasse and Guichard (2000), https://doi.org/10.1109/83.841532
- Geraud, Carlinet, Crozet and Najman (2013), https://doi.org/10.1007/978-3-642-38294-9_9
"""

from __future__ import annotations

import heapq

import numpy as np

from ... import _accel
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image
from ._build import find, pixel_array
from .ComponentTree import ComponentTree


def _interpolate(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bound at every point of the grid holding the pixels, the
    edges between them and the corners between those."""
    bounds = []
    for reduce in (np.minimum, np.maximum):
        grid = np.empty((2 * values.shape[0] - 1, 2 * values.shape[1] - 1))
        grid[::2, ::2] = values
        grid[1::2, ::2] = reduce(values[:-1], values[1:])
        grid[:, 1::2] = reduce(grid[:, :-1:2], grid[:, 2::2])
        bounds.append(grid)
    return bounds[0], bounds[1]


def _neighbours(n: int, height: int, width: int):
    y, x = divmod(n, width)
    if x > 0:
        yield n - 1
    if x < width - 1:
        yield n + 1
    if y > 0:
        yield n - width
    if y < height - 1:
        yield n + width


def _propagate(low: list, high: list, height: int, width: int):
    """Visits the points from the first border point, staying at the current
    level for as long as possible."""
    level = low[0]
    order: list[int] = []
    flat = [0.0] * len(low)
    seen = [False] * len(low)
    seen[0] = True
    queues: dict[float, list[int]] = {level: [0]}
    above: list[float] = []
    below: list[float] = []  # negated
    while queues:
        if level not in queues:
            while above and above[0] not in queues:
                heapq.heappop(above)
            while below and -below[0] not in queues:
                heapq.heappop(below)
            candidates = ([above[0]] if above else []) + ([-below[0]] if below else [])
            level = min(candidates, key=lambda v: abs(v - level))
        queue = queues[level]
        n = queue.pop()
        if not queue:
            del queues[level]
        order.append(n)
        flat[n] = level
        for m in _neighbours(n, height, width):
            if seen[m]:
                continue
            seen[m] = True
            at = min(max(level, low[m]), high[m])
            if at not in queues:
                queues[at] = []
                if at > level:
                    heapq.heappush(above, at)
                elif at < level:
                    heapq.heappush(below, -at)
            queues[at].append(m)
    return order, flat


def _shapes(low: np.ndarray, high: np.ndarray, image: np.ndarray, points: np.ndarray):
    """The parent and altitude of every node: ``low`` and ``high`` bound each
    point of the interpolated grid, and ``points`` are the pixels' places in it."""
    height, width = low.shape
    order, level = _propagate(low.ravel().tolist(), high.ravel().tolist(), height, width)

    # Union-find in reverse order gives a parent for every grid point.
    up = list(range(len(order)))
    root = [-1] * len(order)
    for n in reversed(order):
        up[n] = root[n] = n
        for m in _neighbours(n, height, width):
            if root[m] >= 0:
                r = find(root, m)
                if r != n:
                    up[r] = root[r] = n
    for n in order:
        if level[up[up[n]]] == level[up[n]]:
            up[n] = up[up[n]]

    # A node per level component; keep those holding pixels of their own or
    # joining several kept nodes.
    first = order[0]
    canonical = [n for n in order if n == first or level[up[n]] != level[n]]
    below: dict[int, list[int]] = {n: [] for n in canonical}
    for i, n in enumerate(points.tolist()):
        below[n if n in below else up[n]].append(i)

    parent = list(range(image.size))
    altitude = image.ravel().tolist()
    for n in reversed(canonical):
        children = below[n]
        if len(children) > 1 or (children and children[0] < image.size):
            node = len(parent)
            parent.append(node)
            altitude.append(level[n])
            for child in children:
                parent[child] = node
            children = [node]
        if n != first:
            below[up[n]].extend(children)
    return parent, altitude


class TreeOfShapes(Algorithm):
    """The level-set components of a mono-channel image with their holes filled,
    ordered by inclusion. It treats bright and dark structures alike. The image
    is framed by the median of its border pixels, which fixes what counts as
    outside."""

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: ComponentTree = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        values = pixel_array(self.input, mono=True)
        image = values.astype(np.float64)
        border = np.ones(image.shape, bool)
        border[1:-1, 1:-1] = False
        framed = np.pad(image, 1, constant_values=np.median(image[border]))

        low, high = _interpolate(framed)
        height, width = low.shape
        ys, xs = np.divmod(np.arange(values.size), values.shape[1])
        points = (2 * ys + 2) * width + (2 * xs + 2)
        if _accel.native is not None:
            parent_b, altitude_b = _accel.native.tree_of_shapes(
                low.astype("<f8").tobytes(),
                high.astype("<f8").tobytes(),
                height,
                width,
                image.astype("<f8").tobytes(),
                points.astype("<i8").tobytes(),
            )
            parent, altitude = np.frombuffer(parent_b, "<u8"), np.frombuffer(altitude_b, "<f8")
        else:
            parent, altitude = _shapes(low, high, image, points)

        self.output = ComponentTree(parent, altitude, values.shape, values)

    @staticmethod
    def invoke(image: Image | np.ndarray) -> ComponentTree:
        return TreeOfShapes().preprocess(image)
