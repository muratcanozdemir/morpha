"""Convex hull of a set of points (monotone chain)."""

from __future__ import annotations

from typing import cast
from ..._numerics import Point


def _cross(o: Point, a: Point, b: Point) -> int:
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)


def quickhull(points) -> list[Point]:
    """Convex hull of ``points`` (may contain ``None``), CCW order."""
    pts = sorted((p for p in points if p is not None), key=lambda p: (p.x, p.y))
    n = len(pts)
    if n < 3:
        return list(pts)

    h = cast("list[Point]", [None] * (2 * n))
    k = 0
    for i in range(n):
        while k >= 2 and _cross(h[k - 2], h[k - 1], pts[i]) <= 0:
            k -= 1
        h[k] = pts[i]
        k += 1

    t = k + 1
    for i in range(n - 2, -1, -1):
        while k >= t and _cross(h[k - 2], h[k - 1], pts[i]) <= 0:
            k -= 1
        h[k] = pts[i]
        k += 1

    return h[: k - 1]
