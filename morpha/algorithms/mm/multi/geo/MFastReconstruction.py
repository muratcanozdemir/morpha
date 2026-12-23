"""Hybrid reconstruction (Vincent, 1993) under a total vector ordering.

References:

- Vincent (1993), https://doi.org/10.1109/83.217222
"""

from __future__ import annotations

from collections import deque

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireNoNaN, requireSameDimensions
from ....._numerics import Point
from .....Algorithm import Algorithm
from .....DoubleImage import DoubleImage
from .....GlobalException import GlobalException
from .....Image import Image
from .....util.ordering import AlgebraicOrdering

CONNECTIVITY4 = 4
CONNECTIVITY8 = 8


class MFastReconstruction(Algorithm):
    CONNECTIVITY4 = CONNECTIVITY4
    CONNECTIVITY8 = CONNECTIVITY8

    def __init__(self):
        super().__init__()
        self.marker: Image = UNSET
        self.mask: Image = UNSET
        self.connectivity: int = CONNECTIVITY8
        self.inverse: bool = False
        self.output: Image = UNSET
        self.or_: AlgebraicOrdering = UNSET
        self.inputFields = "marker,mask,connectivity,inverse,or_"
        self.outputFields = "output"

        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        requireNoNaN(self.marker, self.mask)
        requireSameDimensions(self.marker, self.mask)
        if self.connectivity not in (CONNECTIVITY4, CONNECTIVITY8):
            raise GlobalException("The connectivity must be 4 or 8")
        # Double if either argument is, so that no mask value is quantised.
        if isinstance(self.mask, DoubleImage):
            self.output = DoubleImage(self.marker, True)
        else:
            self.output = self.marker.newInstance(True)

        self.xdim = self.marker.getXDim()
        self.ydim = self.marker.getYDim()

        f: deque[Point] = deque()

        for y in range(self.ydim):
            for x in range(self.xdim):
                if not self.inverse:
                    self.output.setVXYDouble(
                        x, y, self.or_.min(self._minForward(x, y), self.mask.getVXYDouble(x, y))
                    )
                else:
                    self.output.setVXYDouble(
                        x, y, self.or_.max(self._maxForward(x, y), self.mask.getVXYDouble(x, y))
                    )

        for y in range(self.ydim - 1, -1, -1):
            for x in range(self.xdim - 1, -1, -1):
                if not self.inverse:
                    self.output.setVXYDouble(
                        x, y, self.or_.min(self._minBackward(x, y), self.mask.getVXYDouble(x, y))
                    )
                else:
                    self.output.setVXYDouble(
                        x, y, self.or_.max(self._maxBackward(x, y), self.mask.getVXYDouble(x, y))
                    )
                if self._updateFifo(x, y, self.inverse):
                    f.append(Point(x, y))

        while f:
            p = f.popleft()
            self._checkNeighbours(p.x, p.y, f, self.output.getVXYDouble(p.x, p.y), self.inverse)

    # ------------------------------------------------------------------
    def _maxForward(self, x: int, y: int):
        val = self.output.getVXYDouble(x, y)
        if x > 0:
            val = self.or_.min(val, self.output.getVXYDouble(x - 1, y))
        if y > 0:
            val = self.or_.min(val, self.output.getVXYDouble(x, y - 1))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x > 0 and y > 0:
            val = self.or_.min(val, self.output.getVXYDouble(x - 1, y - 1))
        if x < self.xdim - 1 and y > 0:
            val = self.or_.min(val, self.output.getVXYDouble(x + 1, y - 1))
        return val

    def _maxBackward(self, x: int, y: int):
        val = self.output.getVXYDouble(x, y)
        if x < self.xdim - 1:
            val = self.or_.min(val, self.output.getVXYDouble(x + 1, y))
        if y < self.ydim - 1:
            val = self.or_.min(val, self.output.getVXYDouble(x, y + 1))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x < self.xdim - 1 and y < self.ydim - 1:
            val = self.or_.min(val, self.output.getVXYDouble(x + 1, y + 1))
        if x > 0 and y < self.ydim - 1:
            val = self.or_.min(val, self.output.getVXYDouble(x - 1, y + 1))
        return val

    def _minForward(self, x: int, y: int):
        val = self.output.getVXYDouble(x, y)
        if x > 0:
            val = self.or_.max(val, self.output.getVXYDouble(x - 1, y))
        if y > 0:
            val = self.or_.max(val, self.output.getVXYDouble(x, y - 1))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x > 0 and y > 0:
            val = self.or_.max(val, self.output.getVXYDouble(x - 1, y - 1))
        if x < self.xdim - 1 and y > 0:
            val = self.or_.max(val, self.output.getVXYDouble(x + 1, y - 1))
        return val

    def _minBackward(self, x: int, y: int):
        val = self.output.getVXYDouble(x, y)
        if x < self.xdim - 1:
            val = self.or_.max(val, self.output.getVXYDouble(x + 1, y))
        if y < self.ydim - 1:
            val = self.or_.max(val, self.output.getVXYDouble(x, y + 1))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x < self.xdim - 1 and y < self.ydim - 1:
            val = self.or_.max(val, self.output.getVXYDouble(x + 1, y + 1))
        if x > 0 and y < self.ydim - 1:
            val = self.or_.max(val, self.output.getVXYDouble(x - 1, y + 1))
        return val

    # ------------------------------------------------------------------
    def _checkFifo(self, x: int, y: int, val, inverse: bool) -> bool:
        if not inverse:
            return (
                self.or_.compare(self.output.getVXYDouble(x, y), val) < 0
                and self.or_.compare(self.output.getVXYDouble(x, y), self.mask.getVXYDouble(x, y))
                < 0
            )
        return (
            self.or_.compare(self.output.getVXYDouble(x, y), val) > 0
            and self.or_.compare(self.output.getVXYDouble(x, y), self.mask.getVXYDouble(x, y)) > 0
        )

    def _updateFifo(self, x: int, y: int, inverse: bool) -> bool:
        val = self.output.getVXYDouble(x, y)
        if x < self.xdim - 1 and self._checkFifo(x + 1, y, val, inverse):
            return True
        if y < self.ydim - 1 and self._checkFifo(x, y + 1, val, inverse):
            return True
        if self.connectivity == CONNECTIVITY4:
            return False
        if x < self.xdim - 1 and y < self.ydim - 1 and self._checkFifo(x + 1, y + 1, val, inverse):
            return True
        if x > 0 and y < self.ydim - 1 and self._checkFifo(x - 1, y + 1, val, inverse):
            return True
        return False

    # ------------------------------------------------------------------
    def _checkNeighbours(self, x: int, y: int, f: "deque[Point]", val, inverse: bool) -> None:
        if x > 0:
            self._checkPixel(x - 1, y, f, val, inverse)
        if y > 0:
            self._checkPixel(x, y - 1, f, val, inverse)
        if x < self.xdim - 1:
            self._checkPixel(x + 1, y, f, val, inverse)
        if y < self.ydim - 1:
            self._checkPixel(x, y + 1, f, val, inverse)
        if self.connectivity == CONNECTIVITY4:
            return
        if x > 0 and y > 0:
            self._checkPixel(x - 1, y - 1, f, val, inverse)
        if x > 0 and y < self.ydim - 1:
            self._checkPixel(x - 1, y + 1, f, val, inverse)
        if x < self.xdim - 1 and y > 0:
            self._checkPixel(x + 1, y - 1, f, val, inverse)
        if x < self.xdim - 1 and y < self.ydim - 1:
            self._checkPixel(x + 1, y + 1, f, val, inverse)

    def _checkPixel(self, x: int, y: int, f: "deque[Point]", val, inverse: bool) -> None:
        if (
            not inverse
            and self.or_.compare(self.output.getVXYDouble(x, y), val) < 0
            and self.or_.compare(self.mask.getVXYDouble(x, y), self.output.getVXYDouble(x, y)) != 0
        ):
            self.output.setVXYDouble(x, y, self.or_.min(val, self.mask.getVXYDouble(x, y)))
            f.append(Point(x, y))
        elif (
            inverse
            and self.or_.compare(self.output.getVXYDouble(x, y), val) > 0
            and self.or_.compare(self.mask.getVXYDouble(x, y), self.output.getVXYDouble(x, y)) != 0
        ):
            self.output.setVXYDouble(x, y, self.or_.max(val, self.mask.getVXYDouble(x, y)))
            f.append(Point(x, y))

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(
        marker: AnyImage, mask: AnyImage, connectivity: int, inverse: bool, or_: AlgebraicOrdering
    ) -> AnyImage:
        return MFastReconstruction().preprocess(marker, mask, connectivity, inverse, or_)
