"""Distances between two vectors, such as histograms or pixels, or between two points."""

from __future__ import annotations

import math

from .._numerics import det_acos, fdiv


class Distance:
    @staticmethod
    def _mismatch() -> float:
        raise ValueError("Distance: Incompatible vector lengths")

    # ------------------------------------------------------------------
    @staticmethod
    def euclidean(p, q) -> float:
        """Euclidean distance."""
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        for i in range(len(p)):
            distance += (p[i] - q[i]) * (p[i] - q[i])
        return math.sqrt(distance)

    @staticmethod
    def EuclideanDistance(*args) -> float:
        """EuclideanDistance(x1, y1, x2, y2) or EuclideanDistance(p1, p2)."""
        if len(args) == 2:
            p1, p2 = args
            return Distance.EuclideanDistance(p1.x, p1.y, p2.x, p2.y)
        x1, y1, x2, y2 = args
        return math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))

    @staticmethod
    def spectralAngleDistance(p, q) -> float:
        """The angle between two vectors in radians, whatever their lengths; NaN if one is zero."""
        if len(p) != len(q):
            return Distance._mismatch()
        from .Tools import Tools

        dotProduct = Tools.dotProduct(p, q)
        norm1 = Tools.EuclideanNorm(p)
        norm2 = Tools.EuclideanNorm(q)

        # Both norms are 0 for zero vectors, and accumulated rounding can push the ratio just
        # outside [-1, 1].
        cosine = fdiv(dotProduct, norm1 * norm2)
        # Rounding can push a cosine just outside [-1, 1]; NaN (zero vector) stays NaN.
        return det_acos(min(max(cosine, -1.0), 1.0) if cosine == cosine else cosine)
