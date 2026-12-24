"""Helpers shared by the algorithms: the neighbour offsets, comparison within an epsilon, vector
arithmetic and geometry on points.
"""

from __future__ import annotations

import math

import numpy as np

from .._numerics import (
    Point,
    det_acos,
    det_atan2,
    fdiv,
    trunc_div,
)
from .Distance import Distance


class Tools:
    epsilon = 1.0e-8

    # 4-connected neighbours first, then the 4 diagonals.
    N = [
        Point(1, 0),
        Point(0, 1),
        Point(-1, 0),
        Point(0, -1),
        Point(1, 1),
        Point(-1, -1),
        Point(-1, 1),
        Point(1, -1),
    ]

    # ------------------------------------------------------------------
    @staticmethod
    def degree2radian(degree: float) -> float:
        """Degrees to radians."""
        return degree * math.pi / 180.0

    @staticmethod
    def cmpr(d1: float, d2: float) -> int:
        """Three-way compare with an absolute epsilon of 1e-8."""
        if d1 == d2:  # infinities too, whose difference is NaN
            return 0
        diff = d1 - d2
        if -1.0e-8 <= diff <= 1.0e-8:
            return 0
        if diff > 0.0:
            return 1
        return -1

    # ------------------------------------------------------------------
    @staticmethod
    def VAddC(v, c: float):
        """``v + c`` as a new array."""
        return np.asarray(v, dtype=np.float64) + c

    # ------------------------------------------------------------------
    @staticmethod
    def EuclideanNorm(v) -> float:
        """The length of the vector ``v``."""
        norm = 0.0
        for i in range(len(v)):
            norm += v[i] * v[i]
        return math.sqrt(norm)

    @staticmethod
    def dotProduct(a, b) -> float:
        """The sum of the products of the entries of ``a`` and ``b``."""
        d = 0.0
        for i in range(len(a)):
            d += a[i] * b[i]
        return d

    # ------------------------------------------------------------------
    @staticmethod
    def volume(img, channel: int) -> float:
        """The sum of the values of one channel, as doubles."""
        d = 0.0
        for x in range(img.getXDim()):
            for y in range(img.getYDim()):
                d += img.getXYCDouble(x, y, channel)
        return d

    # ------------------------------------------------------------------
    @staticmethod
    def circularVolume(img, channel: int, circleIndex: int, howManyCircles: int) -> float:
        """The volume within the ``circleIndex``-th (from 0) of ``howManyCircles`` nested discs
        about the centre; the last disc is the whole image."""
        centerX = trunc_div(img.getXDim(), 2)
        centerY = trunc_div(img.getYDim(), 2)

        radius = trunc_div((circleIndex + 1) * min(centerX, centerY), howManyCircles)
        if circleIndex + 1 == howManyCircles:
            radius = 2147483647

        d = 0.0
        for x in range(img.getXDim()):
            for y in range(img.getYDim()):
                if Distance.EuclideanDistance(x, y, centerX, centerY) <= radius:
                    d += img.getXYCDouble(x, y, channel)
        return d

    @staticmethod
    def regularAngularVolumes(img, angleIndex: int, howManyAngles: int) -> float:
        """The sum, right of the middle column, of the pixels whose direction from the centre lies
        in the ``angleIndex``-th (from 0) of ``howManyAngles`` equal sectors of a half turn."""
        xdim = img.getXDim()
        ydim = img.getYDim()

        theta = math.pi / howManyAngles

        angle1 = (angleIndex + 1) % howManyAngles * theta
        angle2 = angleIndex * theta
        if angleIndex == howManyAngles - 1:
            angle1 = math.pi

        d = 0.0
        for x in range(trunc_div(xdim, 2), xdim):
            for y in range(ydim):
                _x = x - trunc_div(xdim, 2)
                if y <= trunc_div(ydim, 2):
                    _y = trunc_div(ydim, 2) - y
                else:
                    _y = -1 * (y - trunc_div(ydim, 2))
                myAngle = det_atan2(_y, _x)
                if myAngle < 0.0:
                    myAngle += math.pi
                if angle1 >= myAngle >= angle2:
                    d += img.getXYDouble(x, y)
        return d

    @staticmethod
    def numberOfDifferentPixels(img1, img2) -> int:
        """How many pixels differ in byte value, or -1 if the images differ in size."""
        if not img1.hasSameDimensionsAs(img2):
            return -1
        counter = 0
        for x in range(img1.getXDim()):
            for y in range(img1.getYDim()):
                if img2.getXYByte(x, y) != img1.getXYByte(x, y):
                    counter += 1
        return counter

    # ------------------------------------------------------------------
    @staticmethod
    def getAngleABC(a, b, c) -> int:
        """The angle at ``b`` between ``a`` and ``c`` in whole degrees, negative where the cross
        product of ``b - a`` and ``b - c`` is."""
        ab = Point(b.x - a.x, b.y - a.y)
        cb = Point(b.x - c.x, b.y - c.y)

        dot = ab.x * cb.x + ab.y * cb.y

        abSqr = ab.x * ab.x + ab.y * ab.y
        cbSqr = cb.x * cb.x + cb.y * cb.y

        # A degenerate triangle makes abSqr or cbSqr zero.
        cosSqr = fdiv(fdiv(dot * dot, abSqr), cbSqr)

        cos2 = 2.0 * cosSqr - 1.0

        if cos2 >= 1.0:
            alpha2 = 0.0
        elif cos2 <= -1.0:
            alpha2 = math.pi
        else:
            alpha2 = det_acos(cos2)

        rslt = alpha2 / 2.0
        rs = rslt * 180.0 / math.pi
        if dot < 0.0:
            rs = 180.0 - rs

        det = ab.x * cb.y - ab.y * cb.x
        if det < 0.0:
            rs = -rs
        return math.floor(rs + 0.5)

    # ------------------------------------------------------------------
    @staticmethod
    def centroid(points):
        """The mean of ``points``, truncated to whole pixels."""
        p = Point(0, 0)
        for q in points:
            p.x += q.x
            p.y += q.y
        p.x = trunc_div(p.x, len(points))
        p.y = trunc_div(p.y, len(points))
        return p

    @staticmethod
    def drawLine(p1, p2):
        """Bresenham rasterisation of the segment from ``p1`` to ``p2``, both included."""
        x, y = p1.x, p1.y
        dx, dy = abs(p2.x - x), -abs(p2.y - y)
        sx, sy = (1 if p2.x >= x else -1), (1 if p2.y >= y else -1)
        error = dx + dy
        line = [Point(x, y)]
        while (x, y) != (p2.x, p2.y):
            doubled = 2 * error
            if doubled >= dy:
                error += dy
                x += sx
            if doubled <= dx:
                error += dx
                y += sy
            line.append(Point(x, y))
        return line

    # ------------------------------------------------------------------
