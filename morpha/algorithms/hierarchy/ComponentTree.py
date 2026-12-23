"""A tree over the pixels of an image: max-tree, min-tree, tree of shapes, or a hierarchy of
partitions.
"""

from __future__ import annotations

import numpy as np

from ..._interop import from_numpy
from ...GlobalException import GlobalException
from ...Image import Image

RULES = ("direct", "min", "max", "subtractive")


class ComponentTree:
    """Nodes are numbered ``0 .. size - 1``. The first ``height * width`` are
    the pixels, in row order, and are the leaves. Every child has a smaller
    number than its parent, and the root is last and is its own parent.

    ``parent`` and ``altitude`` are read-only arrays over the nodes. A node
    stands for the set of pixels below it. In the max-tree, min-tree and tree
    of shapes the components are the internal nodes, and every pixel hangs
    from the smallest component holding it, at the same altitude. Attributes are arrays over the
    nodes too, so a filter is a boolean array such as ``tree.area() >= 20``.
    """

    def __init__(self, parent, altitude, shape: tuple[int, int], values):
        self.parent = np.array(parent, dtype=np.int64)
        self.altitude = np.array(altitude, dtype=np.float64)
        self.shape = shape
        self.values = np.array(values)
        for array in (self.parent, self.altitude, self.values):
            array.flags.writeable = False

    @property
    def size(self) -> int:
        return self.parent.size

    @property
    def leaves(self) -> int:
        return self.shape[0] * self.shape[1]

    @property
    def root(self) -> int:
        return self.size - 1

    def members(self, node: int) -> np.ndarray:
        """Boolean ``(height, width)`` mask of the pixels of ``node``."""
        if not 0 <= node < self.size:
            raise GlobalException(f"node must be from 0 to {self.size - 1}, got {node}")
        inside = np.zeros(self.size, dtype=bool)
        inside[node] = True
        parent = self.parent.tolist()
        for n in range(node - 1, -1, -1):
            inside[n] = inside[parent[n]]
        return inside[: self.leaves].reshape(self.shape)

    # ------------------------------------------------------------------ Attributes.
    def accumulate(self, leaf_values, ufunc=np.add) -> np.ndarray:
        """Each node's ``ufunc`` reduction of ``leaf_values`` (one row per
        pixel) over its pixels."""
        leaf_values = np.asarray(leaf_values)
        out = np.empty((self.size, *leaf_values.shape[1:]), dtype=leaf_values.dtype)
        out[: self.leaves] = leaf_values
        if self.size == self.leaves:
            return out
        # Group the children of each parent, then visit parents bottom up.
        children = np.argsort(self.parent[:-1], kind="stable")
        parents = self.parent[children]
        starts = np.flatnonzero(np.r_[True, parents[1:] != parents[:-1]])
        ends = np.r_[starts[1:], children.size]
        for p, start, end in zip(parents[starts].tolist(), starts.tolist(), ends.tolist()):
            out[p] = ufunc.reduce(out[children[start:end]], axis=0)
        return out

    def area(self) -> np.ndarray:
        """Number of pixels."""
        return self.accumulate(np.ones(self.leaves, dtype=np.int64))

    def height(self) -> np.ndarray:
        """Largest altitude difference between the node and a leaf below it."""
        leaf = self.altitude[: self.leaves]
        high = self.accumulate(leaf, np.maximum)
        low = self.accumulate(leaf, np.minimum)
        return np.maximum(high - self.altitude, self.altitude - low)

    def volume(self) -> np.ndarray:
        """``area * |altitude - parent altitude|`` summed over the node and the
        nodes below it."""
        area = self.area()
        out = area * np.abs(self.altitude - self.altitude[self.parent])
        parent = self.parent.tolist()
        total = out.tolist()
        for n in range(self.size - 1):
            total[parent[n]] += total[n]
        return np.array(total, dtype=np.float64)

    def mean(self) -> np.ndarray:
        """Mean pixel value, per channel."""
        total = self.accumulate(self._leafValues())
        area = self.area()
        return total / area.reshape((-1,) + (1,) * (total.ndim - 1))

    def variance(self) -> np.ndarray:
        """Population variance of the pixel values, per channel."""
        values = self._leafValues()
        values = values - values.mean(axis=0)
        total = self.accumulate(values)
        squares = self.accumulate(values * values)
        area = self.area().reshape((-1,) + (1,) * (total.ndim - 1))
        mean = total / area
        return np.maximum(squares / area - mean * mean, 0.0)

    def extent(self) -> tuple[np.ndarray, np.ndarray]:
        """Width and height of the bounding box."""
        ys, xs = np.divmod(np.arange(self.leaves), self.shape[1])
        sides = [
            self.accumulate(v, np.maximum) - self.accumulate(v, np.minimum) + 1 for v in (xs, ys)
        ]
        return sides[0], sides[1]

    def _leafValues(self) -> np.ndarray:
        values = self.values.astype(np.float64)
        return values.reshape((self.leaves, *values.shape[2:]))

    # ------------------------------------------------------------------ Images.
    def reconstruct(self, keep=None, rule: str = "direct") -> Image:
        """The image obtained by removing the nodes where ``keep`` is false.

        Each pixel takes the altitude of the smallest remaining internal node
        holding it; the root always remains, and the entries of ``keep`` for
        the pixel leaves are ignored. ``rule`` settles criteria that are not
        increasing:

        - ``"direct"``: remove exactly the rejected nodes.
        - ``"min"``: also remove everything below a rejected node.
        - ``"max"``: keep every node that has a kept node below it.
        - ``"subtractive"``: as ``"direct"``, and lower the nodes above a
          removed one by its contrast with its parent.
        """
        if rule not in RULES:
            raise GlobalException(f"rule must be one of {RULES}")
        keep = np.ones(self.size, bool) if keep is None else np.array(keep, dtype=bool)
        if keep.shape != (self.size,):
            raise GlobalException("keep needs one entry per node")
        parent = self.parent.tolist()
        keep[: self.leaves] = False
        kept = keep.tolist()
        kept[self.root] = True
        if rule == "max":
            for n in range(self.size - 1):
                if kept[n]:
                    kept[parent[n]] = True
        elif rule == "min":
            for n in range(self.size - 2, -1, -1):
                kept[n] = kept[n] and kept[parent[n]]

        altitude = self.altitude.tolist()
        out = altitude.copy()
        for n in range(self.size - 2, -1, -1):
            p = parent[n]
            if not kept[n]:
                out[n] = out[p]
            elif rule == "subtractive":
                out[n] = out[p] + altitude[n] - altitude[p]
        image = np.array(out[: self.leaves]).reshape(self.shape)
        return self._image(image)

    def _image(self, values: np.ndarray) -> Image:
        """Altitudes as an image of the input's dtype where they are exact in it."""
        dtype = self.values.dtype
        if dtype == np.bool_ or dtype == np.uint8 or np.issubdtype(dtype, np.integer):
            info = np.iinfo(np.uint8 if dtype == np.bool_ else dtype)
            if info.min <= values.min() and values.max() <= info.max:
                values = values.astype(np.uint8 if dtype == np.bool_ else dtype)
        return from_numpy(values)

    def cut(self, level: float) -> Image:
        """Labels of the partition at ``level``: the largest nodes with altitude
        at most ``level``, numbered from 0 in row order of their first pixel.
        Only for hierarchies of partitions, where altitude never decreases
        towards the root."""
        if np.any(self.altitude > self.altitude[self.parent]):
            raise GlobalException("cut needs altitudes that increase towards the root")
        parent = self.parent.tolist()
        altitude = self.altitude.tolist()
        top = list(range(self.size))
        for n in range(self.size - 2, -1, -1):
            if altitude[parent[n]] <= level:
                top[n] = top[parent[n]]
        _, first, inverse = np.unique(top[: self.leaves], return_index=True, return_inverse=True)
        labels = np.argsort(np.argsort(first))[inverse.reshape(-1)]
        return from_numpy(labels.reshape(self.shape).astype(np.int32))
