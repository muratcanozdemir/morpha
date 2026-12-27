"""A structuring element carrying a real-valued weight per pixel (a kernel)."""

from __future__ import annotations

import math

import numpy as np

from ..._numerics import Point, det_cos, det_exp, det_sin, fdiv, round_offset, trunc_div
from ...DoubleImage import DoubleImage
from ..Distance import Distance
from ..._deprecation import deprecated

TWO_PI = math.tau


class NonFlatSE(DoubleImage):
    __slots__ = ("center", "coords", "_coordsKey")

    def __init__(self, *args):
        """NonFlatSE(center, DoubleImage) | (center, kernel2d) | (NonFlatSE)."""
        if len(args) == 1:
            se = args[0]
            super().__init__(se, False)
            self.center = Point(se.center)
        else:
            center, src = args
            if isinstance(src, DoubleImage):
                super().__init__(src, True)
            else:
                super().__init__(src)  # 2-D kernel, indexed [y][x]
            self.center = center
        self.coords = None
        self._coordsKey: tuple[bytes, int, int] | None = None

    # ------------------------------------------------------------------
    @staticmethod
    def box(*args) -> "NonFlatSE":
        """box(width, height, value) or box(DoubleImage)."""
        if len(args) == 1:
            img = args[0]
            return NonFlatSE(Point(trunc_div(img.getXDim(), 2), trunc_div(img.getYDim(), 2)), img)
        width, height, d = args
        dimg = DoubleImage(width, height, 1)
        dimg.fillDouble(d)
        return NonFlatSE(Point(trunc_div(dimg.getXDim(), 2), trunc_div(dimg.getYDim(), 2)), dimg)

    @staticmethod
    def cylinder(radius: int, height: float) -> "NonFlatSE":
        """The centre and the circle of ``FlatSE.circle``, all at ``height``; the other pixels
        are NaN, outside the element."""
        if radius < 1:
            radius = 1
        size = radius * 2 + 1

        se = NonFlatSE.box(size, size, math.nan)
        se.setXYDouble(se.center.x, se.center.y, height)

        perimeter = 8 * radius
        for i in range(perimeter):
            x = se.center.x + round_offset(radius * det_cos(TWO_PI * i / perimeter))
            y = se.center.y + round_offset(radius * det_sin(TWO_PI * i / perimeter))
            se.setXYDouble(x, y, height)
        return se

    @staticmethod
    def cone(radius: int, height: float) -> "NonFlatSE":
        """A disc whose weights fall from ``height`` at the centre with the distance from it;
        the other pixels are NaN, outside the element."""
        if radius < 1:
            radius = 1
        size = radius * 2 + 1

        se = NonFlatSE.box(size, size, 0.0)

        maxDist = Distance.EuclideanDistance(0, 0, radius, radius)
        for x in range(size):
            for y in range(size):
                dist = Distance.EuclideanDistance(x, y, se.center.x, se.center.y)
                if dist <= radius:
                    se.setXYDouble(x, y, height * (maxDist - dist) / maxDist)
                else:
                    se.setXYDouble(x, y, math.nan)
        return se

    @staticmethod
    def Gaussian(radius: int) -> "NonFlatSE":
        """A Gaussian of standard deviation ``radius / 3``, cut at ``radius`` and summing to 1."""
        if radius < 1:
            radius = 1
        r = radius * 2 + 1

        dimg = DoubleImage(r, r, 1)
        sigma = radius / 3.0
        sigma22 = 2.0 * sigma * sigma
        vector = [det_exp(-(x * x) / sigma22) for x in range(-radius, radius + 1)]

        total = 0.0
        for x in range(r):
            for y in range(r):
                tmp = vector[x] * vector[y]
                dimg.setXYDouble(x, y, tmp)
                total += tmp

        for x in range(r):
            for y in range(r):
                dimg.setXYDouble(x, y, fdiv(dimg.getXYDouble(x, y), total))

        return NonFlatSE(Point(trunc_div(r, 2), trunc_div(r, 2)), dimg)

    # ------------------------------------------------------------------
    @deprecated("numpy.linalg.svd")
    def decompose(self):
        """The row and column elements whose product is this one, or None if there are none.

        Deprecated: use numpy.linalg.svd.
        """
        M = np.empty((self.getYDim(), self.getXDim()), dtype=np.float64)
        for x in range(self.getXDim()):
            for y in range(self.getYDim()):
                M[y, x] = self.getXYDouble(x, y)

        # An element with pixels left out has no row and column factors.
        if np.isnan(M).any() or np.linalg.matrix_rank(M) != 1:
            return None

        U, S, Vt = np.linalg.svd(M)
        s = S[0]
        u0 = U[:, 0]
        v0 = Vt[0, :]
        # Choose the sign that makes the kernels of a non-negative element positive.
        sign = -1.0 if v0.sum() < 0 else 1.0

        hKernel = np.empty((1, self.getXDim()), dtype=np.float64)
        for i in range(self.getXDim()):
            hKernel[0][i] = sign * v0[i] * math.sqrt(s)
        h = NonFlatSE(Point(self.center.x, 0), hKernel)

        vKernel = np.empty((self.getYDim(), 1), dtype=np.float64)
        for i in range(self.getYDim()):
            vKernel[i][0] = sign * u0[i] * math.sqrt(s)
        v = NonFlatSE(Point(0, self.center.y), vKernel)

        return [h, v]

    # ------------------------------------------------------------------
    def reflection(self) -> "NonFlatSE":
        """The element and its weights reflected through its centre."""
        se = NonFlatSE(self)
        se.center = Point(self.getXDim() - 1 - self.center.x, self.getYDim() - 1 - self.center.y)
        for x in range(self.getXDim()):
            for y in range(self.getYDim()):
                se.setXYDouble(
                    self.getXDim() - 1 - x, self.getYDim() - 1 - y, self.getXYDouble(x, y)
                )
        return se

    def getCoords(self):
        """Offsets of every coefficient that is not NaN, the centre first."""
        # Cached until the set of NaN weights or the centre changes.
        key = (np.isnan(self.getDoubleArray()).tobytes(), self.center.x, self.center.y)
        if self.coords is not None and key == self._coordsKey:
            return self.coords
        inside = [
            Point(x - self.center.x, y - self.center.y)
            for x in range(self.getXDim())
            for y in range(self.getYDim())
            if not math.isnan(self.getXYDouble(x, y))
        ]
        self.coords = sorted(inside, key=lambda p: p.x != 0 or p.y != 0)
        self._coordsKey = key
        return self.coords
