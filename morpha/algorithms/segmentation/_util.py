"""Helpers for label images."""

from __future__ import annotations

import numpy as np

from ..._validate import requireLabels
from ...Image import Image


def isSingle(x: int, y: int, xdim: int, ydim: int, img: Image) -> bool:
    """True if pixel ``(x, y)`` shares its label with none of its (up to 8)
    in-bounds neighbours.

    Kept as a scalar, per-pixel function: ``MergeSingletons`` calls this
    against its own ``self.output`` buffer while mutating that same buffer
    in scan order, so a later call can observe an already-relabelled
    neighbour from earlier in the same pass -- a whole-image vectorization
    would have to read a stale snapshot instead. Not vectorizable there;
    ``isSingleArray`` below is the whole-image form for callers (such as
    ``NumberOfSingletons``) that only ever read an untouched label image.
    """
    p = img.getXYInt(x, y)
    for _x in range(x - 1, x + 2):
        for _y in range(y - 1, y + 2):
            if (_x != x or _y != y) and _x >= 0 and _y >= 0 and _x <= xdim - 1 and _y <= ydim - 1:
                q = img.getXYInt(_x, _y)
                if p == q:
                    return False
    return True


def isSingleArray(img: Image) -> np.ndarray:
    xdim, ydim = img.getXDim(), img.getYDim()
    requireLabels(img)
    labels = img.getIntArray().reshape(ydim, xdim)
    hasSame = np.zeros((ydim, xdim), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ys, ye = max(0, -dy), min(ydim, ydim - dy)
            xs, xe = max(0, -dx), min(xdim, xdim - dx)
            if ye <= ys or xe <= xs:
                continue
            center = labels[ys:ye, xs:xe]
            neighbor = labels[ys + dy : ye + dy, xs + dx : xe + dx]
            hasSame[ys:ye, xs:xe] |= center == neighbor
    return ~hasSame


def labelFlatZones(img: Image) -> np.ndarray:
    """Label the 8-connected regions of equal value, from 0, as a ``[y][x]`` array."""
    xdim, ydim = img.getXDim(), img.getYDim()
    requireLabels(img)
    values = img.getIntArray().reshape(ydim, xdim)
    zones = np.full((ydim, xdim), -1, dtype=np.int64)
    count = 0
    for y0 in range(ydim):
        for x0 in range(xdim):
            if zones[y0, x0] >= 0:
                continue
            zones[y0, x0] = count
            stack = [(x0, y0)]
            while stack:
                x, y = stack.pop()
                for v in range(max(y - 1, 0), min(y + 2, ydim)):
                    for u in range(max(x - 1, 0), min(x + 2, xdim)):
                        if zones[v, u] < 0 and values[v, u] == values[y, x]:
                            zones[v, u] = count
                            stack.append((u, v))
            count += 1
    return zones
