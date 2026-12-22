"""Hybrid grey-level reconstruction (Vincent, 1993). ``inverse`` selects reconstruction by
erosion instead of by dilation.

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

CONNECTIVITY4 = 4
CONNECTIVITY8 = 8


class FastGrayReconstruction(Algorithm):
    CONNECTIVITY4 = CONNECTIVITY4
    CONNECTIVITY8 = CONNECTIVITY8

    def __init__(self):
        super().__init__()
        self.marker: Image = UNSET
        self.mask: Image = UNSET
        self.connectivity: int = CONNECTIVITY8
        self.inverse: bool = False
        self.output: Image = UNSET
        self.inputFields = "marker,mask,connectivity,inverse"
        self.outputFields = "output"

        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        requireSameDimensions(self.marker, self.mask)
        if self.connectivity not in (CONNECTIVITY4, CONNECTIVITY8):
            raise GlobalException("The connectivity must be 4 or 8")
        requireNoNaN(self.marker, self.mask)
        # As the pixelwise minimum and maximum do: double if either argument is.
        if isinstance(self.mask, DoubleImage):
            self.output = DoubleImage(self.marker, True)
        else:
            self.output = self.marker.newInstance(True)

        self.xdim = self.marker.getXDim()
        self.ydim = self.marker.getYDim()
        self.cdim = self.marker.getCDim()

        for c in range(self.cdim):
            f: deque[Point] = deque()

            for y in range(self.ydim):
                for x in range(self.xdim):
                    if not self.inverse:
                        self.output.setXYCDouble(
                            x, y, c, min(self._maxForward(x, y, c), self.mask.getXYCDouble(x, y, c))
                        )
                    else:
                        self.output.setXYCDouble(
                            x, y, c, max(self._minForward(x, y, c), self.mask.getXYCDouble(x, y, c))
                        )

            for y in range(self.ydim - 1, -1, -1):
                for x in range(self.xdim - 1, -1, -1):
                    if not self.inverse:
                        self.output.setXYCDouble(
                            x,
                            y,
                            c,
                            min(self._maxBackward(x, y, c), self.mask.getXYCDouble(x, y, c)),
                        )
                    else:
                        self.output.setXYCDouble(
                            x,
                            y,
                            c,
                            max(self._minBackward(x, y, c), self.mask.getXYCDouble(x, y, c)),
                        )
                    if self._updateFifo(x, y, c, self.inverse):
                        f.append(Point(x, y))

            while f:
                p = f.popleft()
                self._checkNeighbours(
                    p.x, p.y, c, f, self.output.getXYCDouble(p.x, p.y, c), self.inverse
                )

    # ------------------------------------------------------------------
    def _minForward(self, x: int, y: int, c: int) -> float:
        val = self.output.getXYCDouble(x, y, c)
        if x > 0:
            val = min(val, self.output.getXYCDouble(x - 1, y, c))
        if y > 0:
            val = min(val, self.output.getXYCDouble(x, y - 1, c))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x > 0 and y > 0:
            val = min(val, self.output.getXYCDouble(x - 1, y - 1, c))
        if x < self.xdim - 1 and y > 0:
            val = min(val, self.output.getXYCDouble(x + 1, y - 1, c))
        return val

    def _minBackward(self, x: int, y: int, c: int) -> float:
        val = self.output.getXYCDouble(x, y, c)
        if x < self.xdim - 1:
            val = min(val, self.output.getXYCDouble(x + 1, y, c))
        if y < self.ydim - 1:
            val = min(val, self.output.getXYCDouble(x, y + 1, c))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x < self.xdim - 1 and y < self.ydim - 1:
            val = min(val, self.output.getXYCDouble(x + 1, y + 1, c))
        if x > 0 and y < self.ydim - 1:
            val = min(val, self.output.getXYCDouble(x - 1, y + 1, c))
        return val

    def _maxForward(self, x: int, y: int, c: int) -> float:
        val = self.output.getXYCDouble(x, y, c)
        if x > 0:
            val = max(val, self.output.getXYCDouble(x - 1, y, c))
        if y > 0:
            val = max(val, self.output.getXYCDouble(x, y - 1, c))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x > 0 and y > 0:
            val = max(val, self.output.getXYCDouble(x - 1, y - 1, c))
        if x < self.xdim - 1 and y > 0:
            val = max(val, self.output.getXYCDouble(x + 1, y - 1, c))
        return val

    def _maxBackward(self, x: int, y: int, c: int) -> float:
        val = self.output.getXYCDouble(x, y, c)
        if x < self.xdim - 1:
            val = max(val, self.output.getXYCDouble(x + 1, y, c))
        if y < self.ydim - 1:
            val = max(val, self.output.getXYCDouble(x, y + 1, c))
        if self.connectivity == CONNECTIVITY4:
            return val
        if x < self.xdim - 1 and y < self.ydim - 1:
            val = max(val, self.output.getXYCDouble(x + 1, y + 1, c))
        if x > 0 and y < self.ydim - 1:
            val = max(val, self.output.getXYCDouble(x - 1, y + 1, c))
        return val

    # ------------------------------------------------------------------
    def _checkFifo(self, x: int, y: int, c: int, val: float, inverse: bool) -> bool:
        if not inverse:
            return self.output.getXYCDouble(x, y, c) < val and self.output.getXYCDouble(
                x, y, c
            ) < self.mask.getXYCDouble(x, y, c)
        return self.output.getXYCDouble(x, y, c) > val and self.output.getXYCDouble(
            x, y, c
        ) > self.mask.getXYCDouble(x, y, c)

    def _updateFifo(self, x: int, y: int, c: int, inverse: bool) -> bool:
        val = self.output.getXYCDouble(x, y, c)
        if x < self.xdim - 1 and self._checkFifo(x + 1, y, c, val, inverse):
            return True
        if y < self.ydim - 1 and self._checkFifo(x, y + 1, c, val, inverse):
            return True
        if self.connectivity == CONNECTIVITY4:
            return False
        if (
            x < self.xdim - 1
            and y < self.ydim - 1
            and self._checkFifo(x + 1, y + 1, c, val, inverse)
        ):
            return True
        if x > 0 and y < self.ydim - 1 and self._checkFifo(x - 1, y + 1, c, val, inverse):
            return True
        return False

    # ------------------------------------------------------------------
    def _checkNeighbours(
        self, x: int, y: int, c: int, f: "deque[Point]", val: float, inverse: bool
    ) -> None:
        if x > 0:
            self._checkPixel(x - 1, y, c, f, val, inverse)
        if y > 0:
            self._checkPixel(x, y - 1, c, f, val, inverse)
        if x < self.xdim - 1:
            self._checkPixel(x + 1, y, c, f, val, inverse)
        if y < self.ydim - 1:
            self._checkPixel(x, y + 1, c, f, val, inverse)
        if self.connectivity == CONNECTIVITY4:
            return
        if x > 0 and y > 0:
            self._checkPixel(x - 1, y - 1, c, f, val, inverse)
        if x > 0 and y < self.ydim - 1:
            self._checkPixel(x - 1, y + 1, c, f, val, inverse)
        if x < self.xdim - 1 and y > 0:
            self._checkPixel(x + 1, y - 1, c, f, val, inverse)
        if x < self.xdim - 1 and y < self.ydim - 1:
            self._checkPixel(x + 1, y + 1, c, f, val, inverse)

    def _checkPixel(
        self, x: int, y: int, c: int, f: "deque[Point]", val: float, inverse: bool
    ) -> None:
        if (
            not inverse
            and self.output.getXYCDouble(x, y, c) < val
            and self.mask.getXYCDouble(x, y, c) != self.output.getXYCDouble(x, y, c)
        ):
            self.output.setXYCDouble(x, y, c, min(val, self.mask.getXYCDouble(x, y, c)))
            f.append(Point(x, y))
        elif (
            inverse
            and self.output.getXYCDouble(x, y, c) > val
            and self.mask.getXYCDouble(x, y, c) != self.output.getXYCDouble(x, y, c)
        ):
            self.output.setXYCDouble(x, y, c, max(val, self.mask.getXYCDouble(x, y, c)))
            f.append(Point(x, y))

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(marker: AnyImage, mask: AnyImage, connectivity: int, inverse: bool) -> AnyImage:
        return FastGrayReconstruction().preprocess(marker, mask, connectivity, inverse)
