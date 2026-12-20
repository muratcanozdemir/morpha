"""A structuring element carrying a real-valued weight per pixel (a kernel)."""

from __future__ import annotations

import math

import numpy as np

from ..._numerics import Point, det_cos, det_exp, det_sin, fdiv, round_half_up, trunc_div
from ...DoubleImage import DoubleImage
from ..Distance import Distance

TWO_PI = 6.283185307179586


class NonFlatSE(DoubleImage):
    __slots__ = ("center", "coords")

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
        if radius < 1:
            radius = 1
        size = radius * 2 + 1

        se = NonFlatSE.box(size, size, -1.0)
        se.setXYDouble(se.center.x, se.center.y, height)

        perimeter = 8 * radius
        for i in range(perimeter):
            x = se.center.x + int(round_half_up(radius * det_cos(TWO_PI * i / perimeter)))
            y = se.center.y + int(round_half_up(radius * det_sin(TWO_PI * i / perimeter)))
            se.setXYDouble(x, y, height)
        return se

    @staticmethod
    def cone(radius: int, height: float) -> "NonFlatSE":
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
                    se.setXYDouble(x, y, -1.0)
        return se

    @staticmethod
    def Gaussian(radius: int) -> "NonFlatSE":
        r = radius * 2 + 1

        dimg = DoubleImage(r, r, 1)
        vector = np.zeros(r, dtype=np.float64)

        sigma = radius / 3.0
        sigma22 = 2.0 * sigma * sigma
        sigmaPi2 = TWO_PI * sigma
        sqrtSigmaPi2 = math.sqrt(sigmaPi2)
        radius2 = radius * radius

        index = 0
        for x in range(-1 * radius, radius + 1):
            distance = x * x
            if distance > radius2:
                vector[index] = 0.0
            else:
                vector[index] = det_exp(-1.0 * distance / sigma22) / sqrtSigmaPi2
            index += 1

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
    def decompose(self):
        M = np.empty((self.getYDim(), self.getXDim()), dtype=np.float64)
        for x in range(self.getXDim()):
            for y in range(self.getYDim()):
                M[y, x] = self.getXYDouble(x, y)

        if np.linalg.matrix_rank(M) != 1:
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
        h = NonFlatSE(Point(trunc_div(self.getXDim(), 2), 0), hKernel)

        vKernel = np.empty((self.getYDim(), 1), dtype=np.float64)
        for i in range(self.getYDim()):
            vKernel[i][0] = sign * u0[i] * math.sqrt(s)
        v = NonFlatSE(Point(0, trunc_div(self.getYDim(), 2)), vKernel)

        return [h, v]

    # ------------------------------------------------------------------
    def reflection(self) -> "NonFlatSE":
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
        if self.coords is not None:
            return self.coords
        inside = [
            Point(x - self.center.x, y - self.center.y)
            for x in range(self.getXDim())
            for y in range(self.getYDim())
            if not math.isnan(self.getXYDouble(x, y))
        ]
        self.coords = sorted(inside, key=lambda p: p.x != 0 or p.y != 0)
        return self.coords
