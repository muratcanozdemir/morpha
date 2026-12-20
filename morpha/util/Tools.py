from __future__ import annotations

import math
import random

import numpy as np

from .._numerics import (
    Point,
    det_acos,
    det_atan2,
    det_cos,
    det_pow,
    det_sin,
    fdiv,
    trunc_div,
    trunc_int32,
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
    def radian2degree(radian: float) -> float:
        return radian * 180.0 / 3.141592653589793

    @staticmethod
    def degree2radian(degree: float) -> float:
        return degree * 3.141592653589793 / 180.0

    @staticmethod
    def factorial(n: int) -> float:
        if n < 0:
            return 0.0
        if n == 0:
            return 1.0
        return n * Tools.factorial(n - 1)

    @staticmethod
    def cmpr(d1: float, d2: float) -> int:
        """Three-way compare with an absolute epsilon of 1e-8."""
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

    @staticmethod
    def VSub(v1, v2):
        """``v1 - v2`` as a new array."""
        if len(v1) != len(v2):
            raise ValueError("Incompatible vector lengths")
        return np.asarray(v1, dtype=np.float64) - np.asarray(v2, dtype=np.float64)

    @staticmethod
    def shuffle(array) -> None:
        """Fisher-Yates in place."""
        for i in range(len(array) - 1, 0, -1):
            j = random.randint(0, i)
            array[j], array[i] = array[i], array[j]

    @staticmethod
    def Vext(v, dim: int):
        newVector = np.empty(len(v) - dim, dtype=np.float64)
        for i in range(len(newVector)):
            newVector[i] = v[dim + i]
        return newVector

    # ------------------------------------------------------------------
    @staticmethod
    def EuclideanDistance(v, w) -> float:
        """Integer-vector Euclidean distance."""
        total = 0
        for i in range(len(v)):
            total += (v[i] - w[i]) * (v[i] - w[i])
        return math.sqrt(total)

    @staticmethod
    def euclideanDistance(v, w) -> float:
        total = 0.0
        for i in range(len(v)):
            total += (v[i] - w[i]) * (v[i] - w[i])
        return math.sqrt(total)

    @staticmethod
    def EuclideanNorm(v) -> float:
        norm = 0.0
        for i in range(len(v)):
            norm += v[i] * v[i]
        return math.sqrt(norm)

    @staticmethod
    def norm(a) -> float:
        d = 0.0
        for i in range(len(a)):
            d += a[i] * a[i]
        return math.sqrt(d)

    @staticmethod
    def dotProduct(a, b) -> float:
        d = 0.0
        for i in range(len(a)):
            d += a[i] * b[i]
        return d

    # ------------------------------------------------------------------
    @staticmethod
    def volumeAll(img) -> float:
        d = 0.0
        for c in range(img.getCDim()):
            d += Tools.volume(img, c)
        return d

    @staticmethod
    def volume(img, channel: int) -> float:
        d = 0.0
        for x in range(img.getXDim()):
            for y in range(img.getYDim()):
                d += img.getXYCDouble(x, y, channel)
        return d

    @staticmethod
    def hueDistance(h: float, ref: float) -> float:
        a = abs(ref - h)
        if a <= 0.5:
            return a
        return 1.0 - a

    # ------------------------------------------------------------------
    @staticmethod
    def circularVolume(img, channel: int, circleIndex: int, howManyCircles: int) -> float:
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
    def circularMoment(
        img, channel: int, circleIndex: int, howManyCircles: int, moment: int
    ) -> float:
        from ..algorithms.statistical.InvariantMoment import InvariantMoment

        centerX = trunc_div(img.getXDim(), 2)
        centerY = trunc_div(img.getYDim(), 2)

        radius = trunc_div((circleIndex + 1) * min(centerX, centerY), howManyCircles)
        if circleIndex + 1 == howManyCircles:
            radius = 2147483647

        xdim = img.getXDim()
        ydim = img.getYDim()

        tmp = img.getChannel(channel)
        tmp.fillDouble(0.0)
        for x in range(xdim):
            for y in range(ydim):
                if Distance.EuclideanDistance(x, y, centerX, centerY) <= radius:
                    tmp.setXYDouble(x, y, img.getXYCDouble(x, y, channel))
        return InvariantMoment().preprocess(tmp, moment)[0]

    @staticmethod
    def circularBandVolume(img, channel: int, circleIndex: int, howManyCircles: int) -> float:
        centerX = trunc_div(img.getXDim(), 2)
        centerY = trunc_div(img.getYDim(), 2)

        outerRadius = trunc_div((circleIndex + 1) * min(centerX, centerY), howManyCircles)
        innerRadius = trunc_div(circleIndex * min(centerX, centerY), howManyCircles)
        if circleIndex + 1 == howManyCircles:
            outerRadius = 2147483647

        d = 0.0
        for x in range(img.getXDim()):
            for y in range(img.getYDim()):
                dist = Distance.EuclideanDistance(x, y, centerX, centerY)
                if dist <= outerRadius and dist >= innerRadius:
                    d += img.getXYCDouble(x, y, channel)
        return d

    @staticmethod
    def irregularCircularBandVolumes(img, bandIndex: int) -> float:
        centerX = trunc_div(img.getXDim(), 2)
        centerY = trunc_div(img.getYDim(), 2)

        outerRadius = det_pow(2.0, bandIndex)
        innerRadius = det_pow(2.0, bandIndex - 1)
        if bandIndex == 0 or bandIndex == 1:
            outerRadius = 2.0
            innerRadius = 0.0

        d = 0.0
        for x in range(img.getXDim()):
            for y in range(img.getYDim()):
                dist = Distance.EuclideanDistance(x, y, centerX, centerY)
                if dist <= outerRadius and dist >= innerRadius:
                    d += img.getXYDouble(x, y)
        return d

    @staticmethod
    def irregularCircularBandVolumes2(img, bandIndex: int, howManyCircles: int) -> float:
        xdim = img.getXDim()
        ydim = img.getYDim()

        centerX = trunc_div(xdim, 2)
        centerY = trunc_div(ydim, 2)

        maxRadius = math.sqrt(2.0) * min(trunc_div(xdim, 2), trunc_div(ydim, 2))

        outerRadius = 1.0 / det_pow(2.0, howManyCircles - bandIndex) * maxRadius
        innerRadius = 1.0 / det_pow(2.0, howManyCircles - bandIndex + 1) * maxRadius
        if bandIndex <= 1:
            innerRadius = 0.0

        d = 0.0
        for x in range(xdim):
            for y in range(ydim):
                dist = Distance.EuclideanDistance(x, y, centerX, centerY)
                if dist <= outerRadius and dist >= innerRadius:
                    d += img.getXYDouble(x, y)
        return d

    @staticmethod
    def regularAngularVolumes(img, angleIndex: int, howManyAngles: int) -> float:
        xdim = img.getXDim()
        ydim = img.getYDim()

        theta = 3.141592653589793 / howManyAngles

        angle1 = (angleIndex + 1) % howManyAngles * theta
        angle2 = angleIndex * theta
        if angleIndex == howManyAngles - 1:
            angle1 = 3.141592653589793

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
                    myAngle += 3.141592653589793
                if angle1 >= myAngle >= angle2:
                    d += img.getXYDouble(x, y)
        return d

    # ------------------------------------------------------------------
    @staticmethod
    def normalize(feature):
        mean = Tools.mean(feature)
        sdev = Tools.sdev(feature)

        newFeature = np.empty(len(feature), dtype=np.float64)
        if Tools.cmpr(sdev, 0.0) == 0:
            return None
        for i in range(len(feature)):
            newFeature[i] = (feature[i] - mean) / sdev
        return newFeature

    @staticmethod
    def sdev(feature) -> float:
        mean = Tools.mean(feature)
        sdev = 0.0
        if len(feature) == 0:
            return 0.0
        for i in range(len(feature)):
            sdev += (feature[i] - mean) * (feature[i] - mean)
        sdev /= len(feature)
        return math.sqrt(sdev)

    @staticmethod
    def mean(feature) -> float:
        mean = 0.0
        if len(feature) == 0:
            return 0.0
        for i in range(len(feature)):
            mean += feature[i]
        return mean / len(feature)

    # ------------------------------------------------------------------
    @staticmethod
    def histogramOfDistancesFromCoG(img, histoLength: int):
        xdim = img.getXDim()
        ydim = img.getYDim()
        if img.getCDim() != 1 or histoLength == 0:
            return None

        cog = Tools.centerOfGravity(img)

        numberOfNonZeroPixels = 0
        histo = np.zeros(histoLength, dtype=np.float64)

        minimum = math.inf
        maximum = -math.inf
        for x in range(xdim):
            for y in range(ydim):
                p = img.getXYDouble(x, y)
                if p > 0.0:
                    numberOfNonZeroPixels += 1
                    tmp = Distance.EuclideanDistance(cog.x, cog.y, x, y)
                    minimum = min(minimum, tmp)
                    maximum = max(maximum, tmp)

        coeff = (maximum - minimum) / histoLength
        if numberOfNonZeroPixels == 0:
            return None

        for x in range(xdim):
            for y in range(ydim):
                p = img.getXYDouble(x, y)
                if p > 0.0:
                    tmp = Distance.EuclideanDistance(cog.x, cog.y, x, y)
                    slot = trunc_int32(fdiv(tmp - minimum, coeff)) if coeff > 0.0 else 0
                    histo[min(slot, histoLength - 1)] += 1.0

        for i in range(len(histo)):
            histo[i] /= numberOfNonZeroPixels
        return histo

    @staticmethod
    def avgDistanceFromCoG(img) -> float:
        xdim = img.getXDim()
        ydim = img.getYDim()
        if img.getCDim() != 1:
            return -1.0

        cog = Tools.centerOfGravity(img)

        avgDistance = 0.0
        numberOfNonZeroPixels = 0
        for x in range(xdim):
            for y in range(ydim):
                p = img.getXYDouble(x, y)
                if p > 0.0:
                    numberOfNonZeroPixels += 1
                    avgDistance += Distance.EuclideanDistance(cog.x, cog.y, x, y)

        if numberOfNonZeroPixels != 0:
            return avgDistance / numberOfNonZeroPixels
        return -1.0

    @staticmethod
    def centerOfGravity(img):
        xdim = img.getXDim()
        ydim = img.getYDim()
        if img.getCDim() != 1:
            return None

        cog = Point(0, 0)
        cx = 0.0
        cy = 0.0

        volume = Tools.volume(img, 0)
        for x in range(xdim):
            for y in range(ydim):
                p = img.getXYDouble(x, y)
                if p > 0.0:
                    cx += x * p
                    cy += y * p

        # Volume is 0 for an all-zero image.
        cog.x = trunc_int32(fdiv(cx, volume))
        cog.y = trunc_int32(fdiv(cy, volume))
        return cog

    # ------------------------------------------------------------------
    @staticmethod
    def numberOfNonZeroPixels(img) -> int:
        if img.getCDim() != 1:
            return -1
        counter = 0
        for x in range(img.getXDim()):
            for y in range(img.getYDim()):
                if img.getXYByte(x, y) > 0:
                    counter += 1
        return counter

    @staticmethod
    def numberOfDifferentPixels(img1, img2) -> int:
        if not img1.hasSameDimensionsAs(img2):
            return -1
        counter = 0
        for x in range(img1.getXDim()):
            for y in range(img1.getYDim()):
                if img2.getXYByte(x, y) != img1.getXYByte(x, y):
                    counter += 1
        return counter

    @staticmethod
    def shiftOrigin(img):
        """Move the zero frequency to the centre of a mono-channel image (an fftshift)."""
        output = img.newInstance(False)
        pixels = img.getDoubleArray().reshape(img.getYDim(), img.getXDim())
        output.setDoubleArray(np.fft.fftshift(pixels).reshape(-1))
        return output

    # ------------------------------------------------------------------
    @staticmethod
    def DftMagVol(d) -> float:
        n = len(d)
        real = np.zeros(n, dtype=np.float64)
        imag = np.zeros(n, dtype=np.float64)
        vol = 0.0
        for i in range(n):
            real[i] = imag[i] = 0.0
            for j in range(n):
                real[i] += d[j] * det_cos(-6.283185307179586 * j * i / n)
                imag[i] += d[j] * det_sin(-6.283185307179586 * j * i / n)
            real[i] /= math.sqrt(n)
            imag[i] /= math.sqrt(n)
        for i in range(n):
            vol += math.sqrt(real[i] * real[i] + imag[i] * imag[i])
        return vol

    @staticmethod
    def dftMag1d(d):
        n = len(d)
        real = np.zeros(n, dtype=np.float64)
        imag = np.zeros(n, dtype=np.float64)
        output = np.zeros(n, dtype=np.float64)
        for i in range(n):
            real[i] = imag[i] = 0.0
            for j in range(n):
                real[i] += d[j] * det_cos(-6.283185307179586 * j * i / n)
                imag[i] += d[j] * det_sin(-6.283185307179586 * j * i / n)
            real[i] /= math.sqrt(n)
            imag[i] /= math.sqrt(n)
        for i in range(n):
            output[i] = math.sqrt(real[i] * real[i] + imag[i] * imag[i])
        return output

    # ------------------------------------------------------------------
    @staticmethod
    def superpose(mask, support):
        tmp = support.newInstance(True)
        for x in range(support.getXDim()):
            for y in range(support.getYDim()):
                if not mask.getXYBoolean(x, y):
                    tmp.setXYCByte(x, y, 0, 0)
                    tmp.setXYCByte(x, y, 1, 0)
                    tmp.setXYCByte(x, y, 2, 0)
        return tmp

    @staticmethod
    def getAngleABC(a, b, c) -> float:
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
            alpha2 = 3.141592653589793
        else:
            alpha2 = det_acos(cos2)

        rslt = alpha2 / 2.0
        rs = rslt * 180.0 / 3.141592653589793
        if dot < 0.0:
            rs = 180.0 - rs

        det = ab.x * cb.y - ab.y * cb.x
        if det < 0.0:
            rs = -rs
        return math.floor(rs + 0.5)

    # ------------------------------------------------------------------
    @staticmethod
    def centroid(points):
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
