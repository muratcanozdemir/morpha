"""Constrained connectivity (Soille, 2008) on the 4- or 8-connected pixel graph.

The (alpha, omega)-connected component of a pixel is its largest alpha'-connected
component, alpha' <= alpha, whose global range does not exceed omega. The components of
all alpha' form a tree, built here by merging edges in order of increasing dissimilarity.
"""

from __future__ import annotations

import bisect
from itertools import groupby

import numpy as np

from ..._validate import neighbourhood

_OFFSETS = ((1, 0), (0, 1), (1, 1), (-1, 1))


def _edges(values: np.ndarray, dissimilarity, connectivity: int):
    ydim, xdim = values.shape[:2]
    index = np.arange(ydim * xdim).reshape(ydim, xdim)
    weights, first, second = [], [], []
    # The first two offsets join 4-neighbours; the diagonals follow.
    for dx, dy in _OFFSETS[: connectivity // 2]:
        here = (slice(0, ydim - dy), slice(max(0, -dx), xdim - max(0, dx)))
        there = (slice(dy, ydim), slice(max(0, dx), xdim - max(0, -dx)))
        weights.append(dissimilarity(values[here], values[there]).ravel())
        first.append(index[here].ravel())
        second.append(index[there].ravel())
    return np.concatenate(weights), np.concatenate(first), np.concatenate(second)


def constrained_zones(values: np.ndarray, dissimilarity, alpha, leaf, merge, connectivity=8):
    """Label the (alpha, omega)-connected components of ``values`` (``ydim, xdim[, cdim]``).

    ``leaf(i)`` gives the range statistics of pixel ``i`` and ``merge(parts)`` those of a
    union, or ``None`` if it violates omega. Returns ``(labels, levels)``, both
    ``(ydim, xdim)``: labels count from 1 in column-major order of first appearance, and
    ``levels`` is the largest integer alpha' <= alpha that yields each pixel's component.
    """
    ydim, xdim = values.shape[:2]
    n = ydim * xdim
    weights, first, second = _edges(values, dissimilarity, connectivity)
    keep = np.flatnonzero(weights <= alpha)
    keep = keep[np.argsort(weights[keep], kind="stable")]

    parent = list(range(n))
    node = list(range(n))
    children: list[list[int]] = [[] for _ in range(n)]
    stats = [leaf(i) for i in range(n)]
    level = [0] * n

    def find(p: int) -> int:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    ordered = zip(weights[keep].tolist(), first[keep].tolist(), second[keep].tolist())
    for weight, group in groupby(ordered, key=lambda e: e[0]):
        merged: dict[int, list[int]] = {}
        for _, p, q in group:
            a, b = find(p), find(q)
            if a == b:
                continue
            old_a = merged.pop(a, None) or [node[a]]
            old_b = merged.pop(b, None) or [node[b]]
            parent[b] = a
            merged[a] = old_a + old_b
        for root, kids in merged.items():
            node[root] = len(children)
            children.append(kids)
            parts = [stats[k] for k in kids]
            stats.append(None if any(s is None for s in parts) else merge(parts))
            for k in kids:
                stats[k] = None if stats[k] is None else True
            level.append(weight)

    zone = [0] * n
    levels = [0] * n
    zones = 0
    pending: list[tuple] = [(node[r], None) for r in {find(i) for i in range(n)}]
    while pending:
        top, above = pending.pop()
        if stats[top] is None:
            pending.extend((k, level[top]) for k in children[top])
            continue
        zones += 1
        value = alpha if above is None else above - 1
        below = [top]
        while below:
            k = below.pop()
            if k < n:
                zone[k], levels[k] = zones, value
            else:
                below.extend(children[k])

    labels = relabel(np.asarray(zone).reshape(ydim, xdim))
    return labels, np.asarray(levels).reshape(ydim, xdim)


def relabel(zones: np.ndarray) -> np.ndarray:
    """Renumber positive labels from 1 in column-major order of first appearance."""
    flat = zones.T.ravel()
    ids, first = np.unique(flat, return_index=True)
    ids = ids[np.argsort(first)]
    ids = ids[ids > 0]
    lookup = np.zeros(int(flat.max(initial=0)) + 1, dtype=np.int64)
    lookup[ids] = np.arange(1, len(ids) + 1)
    return lookup[zones]


def marginal_zones(values: np.ndarray, alpha: int, omega: int, connectivity: int = 8):
    """Zones of integer ``(ydim, xdim, cdim)`` data: every channel obeys alpha and omega."""
    flat = values.reshape(-1, values.shape[2]).tolist()

    def merge(parts):
        low = [min(c) for c in zip(*(p[0] for p in parts))]
        high = [max(c) for c in zip(*(p[1] for p in parts))]
        return None if any(h - l > omega for l, h in zip(low, high)) else (low, high)

    def dissimilarity(a, b):
        return np.abs(a - b).max(axis=-1)

    neighbourhood(connectivity)
    return constrained_zones(
        values, dissimilarity, alpha, lambda i: (flat[i], flat[i]), merge, connectivity
    )


def hue_zones(values: np.ndarray, alpha: float, omega: float, connectivity: int = 8):
    """Zones of ``(ydim, xdim)`` hues in [0, 1], with the circular distance."""
    flat = values.ravel().tolist()

    def distance(a, b):
        d = abs(a - b)
        return np.minimum(d, 1.0 - d)

    def farthest(hues: list[float], h: float) -> float:
        # The farthest member is next to the antipode in the circular order.
        i = bisect.bisect_left(hues, (h + 0.5) % 1.0)
        return max(float(distance(hues[j % len(hues)], h)) for j in (i - 1, i))

    def merge(parts):
        parts = sorted(parts, key=lambda p: len(p[0]), reverse=True)
        hues, spread = list(parts[0][0]), parts[0][1]
        for other, inner in parts[1:]:
            spread = max(spread, inner, *(farthest(hues, h) for h in other))
            if spread > omega:
                return None
            for h in other:
                bisect.insort(hues, h)
        return hues, spread

    neighbourhood(connectivity)
    return constrained_zones(
        values, distance, alpha, lambda i: ([flat[i]], 0.0), merge, connectivity
    )
