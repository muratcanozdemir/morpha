"""A flat (binary) structuring element: a BooleanImage plus a centre point. The
morphology operators consume it through :meth:`getCoords`, which returns the
set pixels as offsets from the centre, with (0, 0) first when the centre
itself is set.

``BOX`` marks a rectangle, which lets the dilation/erosion operators take
their separable fast path (an hLine pass followed by a vLine pass) instead of
scanning the full neighbourhood.
"""

from __future__ import annotations

import math

import warnings

from typing import cast
from ..._numerics import Point, det_cos, det_sin, round_offset, trunc_div
from ...BooleanImage import BooleanImage
from ..Distance import Distance
from ..._deprecation import deprecated

TWO_PI = math.tau


class FlatSE(BooleanImage):
    __slots__ = ("center", "coords", "listCoords", "_box", "_coordsKey")

    def __init__(self, xdim: int, ydim: int, center: Point):
        super().__init__(xdim, ydim, 1)
        self.center = center
        self.coords: list[Point] | None = None
        self.listCoords: list[Point] | None = None
        self._coordsKey: tuple[bytes, int, int] | None = None
        self._box = False

    @property
    def BOX(self) -> bool:
        """Whether the element is a full rectangle, so that it splits into two lines. Clearing
        any of its pixels makes it False."""
        return self._box and bool(self.getBooleanArray().all())

    @BOX.setter
    def BOX(self, value: bool) -> None:
        self._box = value

    # ------------------------------------------------------------------
    @staticmethod
    def _sizeControl(size: int) -> int:
        newSize = size
        if newSize < 3:
            warnings.warn("square SE size increased to 3", stacklevel=3)
            newSize = 3
        if newSize % 2 == 0:
            newSize += 1
            warnings.warn(f"square SE modified to odd size {newSize}", stacklevel=3)
        return newSize

    # ------------------------------------------------------------------
    @staticmethod
    def square(size: int, x: int | None = None, y: int | None = None) -> "FlatSE":
        """square(size) or square(size, x, y) with an explicit centre."""
        size = FlatSE._sizeControl(size)
        if x is None:
            se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
            se.fillBoolean(True)
            se.BOX = True
            return se
        se = FlatSE(size, size, Point(x, cast("int", y)))
        se.fillBoolean(True)
        if x == trunc_div(size, 2) and y == trunc_div(size, 2):
            se.BOX = True
        return se

    @staticmethod
    def hollowSquare(size: int) -> "FlatSE":
        """The outline of a ``size`` x ``size`` square, without its centre."""
        size = FlatSE._sizeControl(size)
        se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
        se.fillBoolean(False)
        for x in range(size):
            for y in range(size):
                if x == 0 or x == size - 1 or y == 0 or y == size - 1:
                    se.setXYBoolean(x, y, True)
        return se

    @staticmethod
    def disk(radius: int) -> "FlatSE":
        """The pixels at most ``radius`` from the centre."""
        if radius < 1:
            radius = 1
        size = radius * 2 + 1
        se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
        se.fillBoolean(False)
        for x in range(size):
            for y in range(size):
                if Distance.EuclideanDistance(x, y, se.center.x, se.center.y) <= radius:
                    se.setXYBoolean(x, y, True)
        return se

    @staticmethod
    @deprecated("FlatSE.circle and FlatSE.disk")
    def partiallyFilledDisk(radius: int, radius2: int) -> "FlatSE":
        """``circle(radius)`` with the pixels within ``radius2`` of its centre filled in.

        Deprecated: use FlatSE.circle and FlatSE.disk.
        """
        se = FlatSE.circle(radius)
        size = radius * 2 + 1
        for x in range(size):
            for y in range(size):
                if Distance.EuclideanDistance(x, y, se.center.x, se.center.y) <= radius2:
                    se.setXYBoolean(x, y, True)
        return se

    @staticmethod
    def cross(size: int) -> "FlatSE":
        """The middle row and the middle column of a ``size`` x ``size`` square."""
        size = FlatSE._sizeControl(size)
        se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
        se.fillBoolean(False)
        for x in range(se.xdim):
            for y in range(se.ydim):
                if x == trunc_div(size, 2) or y == trunc_div(size, 2):
                    se.setXYBoolean(x, y, True)
        return se

    @staticmethod
    def hLine(size: int, x: int | None = None) -> "FlatSE":
        """A horizontal line of ``size`` pixels, centred on its pixel ``x``, the middle one by
        default."""
        size = FlatSE._sizeControl(size)
        if x is None:
            x = trunc_div(size, 2)
        se = FlatSE(size, 1, Point(x, 0))
        se.fillBoolean(True)
        return se

    @staticmethod
    def vLine(size: int, y: int | None = None) -> "FlatSE":
        """A vertical line of ``size`` pixels, centred on its pixel ``y``, the middle one by
        default."""
        size = FlatSE._sizeControl(size)
        if y is None:
            y = trunc_div(size, 2)
        se = FlatSE(1, size, Point(0, y))
        se.fillBoolean(True)
        return se

    @staticmethod
    def _arcPoint(se: "FlatSE", radius: int, i: int, perimeter: int) -> tuple[int, int]:
        x = se.center.x + round_offset(radius * det_cos(TWO_PI * i / perimeter))
        y = se.center.y + round_offset(radius * det_sin(TWO_PI * i / perimeter))
        return x, y

    @staticmethod
    def circle(radius: int) -> "FlatSE":
        """The centre and the ``8 * radius`` points of a circle, rounded to pixels."""
        if radius < 1:
            radius = 1
        size = radius * 2 + 1
        se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
        se.fillBoolean(False)
        se.setXYBoolean(radius, radius, True)

        perimeter = 8 * radius
        for i in range(perimeter):
            x, y = FlatSE._arcPoint(se, radius, i, perimeter)
            se.setXYBoolean(x, y, True)
        return se

    @staticmethod
    @deprecated("FlatSE.circle")
    def centerlessCircle(radius: int) -> "FlatSE":
        """The points of ``circle(radius)`` without its centre, also listed by ``getListCoords``.

        Deprecated: use FlatSE.circle.
        """
        if radius < 1:
            radius = 1
        size = radius * 2 + 1
        se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
        se.fillBoolean(False)
        coords: list[Point] = []
        se.listCoords = coords

        perimeter = 8 * radius
        for i in range(perimeter):
            x, y = FlatSE._arcPoint(se, radius, i, perimeter)
            se.setXYBoolean(x, y, True)
            FlatSE._addListCoord(coords, x - se.center.x, y - se.center.y)
        return se

    @staticmethod
    def _addListCoord(a: list, x: int, y: int) -> None:
        for p in a:
            if p.x == x and p.y == y:
                return
        a.append(Point(x, y))

    @staticmethod
    @deprecated("FlatSE.circle")
    def partialArcs(radius: int) -> list["FlatSE"]:
        """The four quarters of ``circle(radius)``, each with the centre.

        Deprecated: use FlatSE.circle.
        """
        return FlatSE._partialArcs(radius, 4)

    @staticmethod
    def _partialArcs(radius: int, n: int) -> list["FlatSE"]:
        if radius < 1:
            radius = 1
        size = radius * 2 + 1

        ses = []
        for j in range(n):
            se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
            se.fillBoolean(False)
            se.setXYBoolean(radius, radius, True)

            perimeter = 8 * radius
            q = trunc_div(perimeter, n)
            for i in range(j * q, q * (j + 1)):
                x, y = FlatSE._arcPoint(se, radius, i, perimeter)
                se.setXYBoolean(x, y, True)
            ses.append(se)
        return ses

    @staticmethod
    @deprecated("FlatSE.circle")
    def partialCircles(radius: int) -> list["FlatSE"]:
        """``circle(radius)`` less one quarter, for each of the four, with the centre.

        Deprecated: use FlatSE.circle.
        """
        if radius < 1:
            radius = 1
        size = radius * 2 + 1

        ses = []
        for j in range(4):
            se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
            se.fillBoolean(False)
            se.setXYBoolean(radius, radius, True)

            perimeter = 8 * radius
            q = trunc_div(perimeter, 4)
            for i in range(perimeter):
                if i < j * q or i >= (j + 1) * q:
                    x, y = FlatSE._arcPoint(se, radius, i, perimeter)
                    se.setXYBoolean(x, y, True)
            ses.append(se)
        return ses

    @staticmethod
    def pointCouples(radius: int) -> list["FlatSE"]:
        """The ``4 * radius`` triplets of a circle: its centre and two opposite points, at
        angles ``pi * k / (4 * radius)``. From radius 6 on, some share their pixels."""
        if radius < 1:
            radius = 1
        size = radius * 2 + 1

        ses = []
        perimeter = 8 * radius
        for i in range(trunc_div(perimeter, 2)):
            se = FlatSE(size, size, Point(trunc_div(size, 2), trunc_div(size, 2)))
            se.fillBoolean(False)
            se.setXYBoolean(se.center.x, se.center.y, True)
            for j in (i, i + trunc_div(perimeter, 2)):
                x, y = FlatSE._arcPoint(se, radius, j, perimeter)
                se.setXYBoolean(x, y, True)
            ses.append(se)
        return ses

    # ------------------------------------------------------------------
    def getHLine(self) -> "FlatSE":
        """The horizontal line factor of a centred rectangle; any other element is returned as is."""
        if not self.BOX:
            return self
        return FlatSE.hLine(self.getXDim(), self.center.x)

    def getVLine(self) -> "FlatSE":
        """The vertical line factor of a centred rectangle; any other element is returned as is."""
        if not self.BOX:
            return self
        return FlatSE.vLine(self.getYDim(), self.center.y)

    def reflection(self) -> "FlatSE":
        """The element reflected through its centre, as a dilation needs."""
        xdim, ydim = self.getXDim(), self.getYDim()
        se = FlatSE(xdim, ydim, Point(xdim - 1 - self.center.x, ydim - 1 - self.center.y))
        se.fillBoolean(False)
        for x in range(xdim):
            for y in range(ydim):
                se.setXYBoolean(xdim - 1 - x, ydim - 1 - y, self.getXYBoolean(x, y))
        se.BOX = self.BOX
        return se

    def getCoords(self):
        """Set pixels as (dx, dy) offsets from the centre, centre first. The centre may lie
        outside the element, which only shifts the offsets.

        Cached until the pixels or the centre change. Callers must not mutate the returned
        Points.
        """
        key = (self.getBooleanArray().tobytes(), self.center.x, self.center.y)
        if self.coords is not None and key == self._coordsKey:
            return self.coords

        size = 0
        for x in range(self.getXDim()):
            for y in range(self.getYDim()):
                if self.getXYBoolean(x, y):
                    size += 1

        coords = cast("list[Point]", [None] * size)

        k = 0
        cx, cy = self.center.x, self.center.y
        # A flat index would wrap a centre outside the element onto another of its pixels.
        if 0 <= cx < self.getXDim() and 0 <= cy < self.getYDim() and self.getXYBoolean(cx, cy):
            coords[k] = Point(0, 0)
            k += 1
        for x in range(self.getXDim()):
            for y in range(self.getYDim()):
                if self.getXYBoolean(x, y) and (x != self.center.x or y != self.center.y):
                    coords[k] = Point(x - self.center.x, y - self.center.y)
                    k += 1
        self.coords = coords
        self._coordsKey = key
        return coords

    @deprecated("getCoords")
    def getListCoords(self):
        """The offsets listed by ``centerlessCircle``, else None.

        Deprecated: use getCoords.
        """
        return self.listCoords
