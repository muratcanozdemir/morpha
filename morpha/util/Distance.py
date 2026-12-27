"""Distances between two vectors, such as histograms or pixels, or between two points."""

from __future__ import annotations

import math

from .._numerics import det_acos, det_sqrt, fdiv
from .._deprecation import deprecated


class Distance:
    @staticmethod
    def _mismatch() -> float:
        raise ValueError("Distance: Incompatible vector lengths")

    # ------------------------------------------------------------------
    @staticmethod
    def euclidean(p, q) -> float:
        """Euclidean distance.

        NumPy: ``np.linalg.norm(np.subtract(p, q))``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        for i in range(len(p)):
            distance += (p[i] - q[i]) * (p[i] - q[i])
        return math.sqrt(distance)

    @staticmethod
    def EuclideanDistance(*args) -> float:
        """EuclideanDistance(x1, y1, x2, y2) or EuclideanDistance(p1, p2).

        NumPy: ``np.hypot(x1 - x2, y1 - y2)``
        """
        if len(args) == 2:
            p1, p2 = args
            return Distance.EuclideanDistance(p1.x, p1.y, p2.x, p2.y)
        x1, y1, x2, y2 = args
        return math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))

    # ------------------------------------------------------------------
    @staticmethod
    @deprecated("NumPy")
    def intersection(p, q) -> float:
        """One less the sum of the smaller entries, for histograms that sum to 1.

        Deprecated: use NumPy.

        NumPy: ``1 - np.minimum(p, q).sum()``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        for i in range(len(p)):
            distance += min(p[i], q[i])
        return 1.0 - distance

    @staticmethod
    @deprecated("NumPy")
    def bhattacharyya(p, q) -> float:
        """The Bhattacharyya distance of two histograms, in the form of the Hellinger distance.

        Deprecated: use NumPy.

        NumPy: ``np.sqrt(max(1 - np.sqrt(np.multiply(p, q)).sum() / np.sqrt(np.sum(p) * np.sum(q)), 0))``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        sumP = 0.0
        for i in range(len(p)):
            sumP += p[i]
        sumQ = 0.0
        for i in range(len(p)):
            sumQ += q[i]
        temp = det_sqrt(sumP * sumQ)
        for i in range(len(p)):
            distance += fdiv(det_sqrt(p[i] * q[i]), temp)
        return det_sqrt(max(1.0 - distance, 0.0))

    @staticmethod
    @deprecated("NumPy")
    def cosine(p, q) -> float:
        """The cosine of the angle between the vectors, a similarity: it grows with likeness.

        Deprecated: use NumPy.

        NumPy: ``np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        sumP = 0.0
        for i in range(len(p)):
            sumP += p[i] * p[i]
        sumQ = 0.0
        for i in range(len(p)):
            sumQ += q[i] * q[i]
        temp = det_sqrt(sumP * sumQ)
        for i in range(len(p)):
            distance += p[i] * q[i]
        # Temp is 0 for a zero vector.
        return fdiv(distance, temp)

    @staticmethod
    def spectralAngleDistance(p, q) -> float:
        """The angle between two vectors in radians, whatever their lengths; NaN if one is zero.

        NumPy: ``np.arccos(np.clip(np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q)), -1, 1))``
        """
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

    @staticmethod
    @deprecated("NumPy")
    def innerProduct(p, q) -> float:
        """The inner product, a similarity: it grows with likeness.

        Deprecated: use NumPy.

        NumPy: ``np.dot(p, q)``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        for i in range(len(p)):
            distance += p[i] * q[i]
        return distance

    @staticmethod
    @deprecated("NumPy")
    def manhattan(p, q) -> float:
        """The sum of the absolute differences.

        Deprecated: use NumPy.

        NumPy: ``np.abs(np.subtract(p, q)).sum()``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        for i in range(len(p)):
            distance += abs(p[i] - q[i])
        return distance

    @staticmethod
    @deprecated("NumPy")
    def chebyshev(p, q) -> float:
        """The largest absolute difference.

        Deprecated: use NumPy.

        NumPy: ``np.abs(np.subtract(p, q)).max()``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = abs(p[0] - q[0])
        for i in range(1, len(p)):
            tmp = abs(p[i] - q[i])
            if tmp > distance:
                distance = tmp
        return distance

    @staticmethod
    @deprecated("NumPy")
    def chiSquare(p, q) -> float:
        """The sum of the squared differences over the sums, where a sum is not 0.

        Deprecated: use NumPy.

        NumPy: ``(np.subtract(p, q) ** 2 / np.where(np.add(p, q) == 0, 1, np.add(p, q))).sum()``
        """
        if len(p) != len(q):
            return Distance._mismatch()
        distance = 0.0
        for i in range(len(p)):
            if p[i] > 0.0 or q[i] > 0.0:
                distance += fdiv((p[i] - q[i]) * (p[i] - q[i]), p[i] + q[i])
        return distance
