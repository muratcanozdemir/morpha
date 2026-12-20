"""Lambda-leveling of a marker towards the input."""

from __future__ import annotations

import numpy as np

from ...._validate import requireSameDimensions
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.Equal import Equal


class GLambdaLeveling(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.lambda_: int | None = None
        self.marker: Image | None = None
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.inputFields = "input,marker,se,lambda_"
        self.outputFields = "output"
        self.cdim = 0
        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        self.cdim = self.input.getCDim()
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        if self.lambda_ < 0 or self.lambda_ > 254:
            raise GlobalException("The lambda value must be \\in [0,254]")

        requireSameDimensions(self.input, self.marker)
        while True:
            tmp = self.marker
            self.marker = self._level(self.marker, self.input)
            if Equal.invoke(self.marker, tmp):
                break
        self.output = self.marker

    def _level(self, marker: Image, input_: Image) -> Image:
        m = marker.getByteArray().reshape(self.ydim, self.xdim, self.cdim)
        i = input_.getByteArray().reshape(self.ydim, self.xdim, self.cdim)
        lam = self.lambda_
        coords = self.se.getCoords()

        localMax = np.zeros((self.ydim, self.xdim, self.cdim), dtype=np.int64)
        localMin = np.full((self.ydim, self.xdim, self.cdim), 255, dtype=np.int64)
        for p in coords:
            px, py = p.x, p.y
            dy0, dy1 = max(0, py), min(self.ydim, py + self.ydim)
            dx0, dx1 = max(0, px), min(self.xdim, px + self.xdim)
            if dy1 <= dy0 or dx1 <= dx0:
                continue
            sy0, sy1 = dy0 - py, dy1 - py
            sx0, sx1 = dx0 - px, dx1 - px
            candidate = m[sy0:sy1, sx0:sx1, :]

            dstMax = localMax[dy0:dy1, dx0:dx1, :]
            localMax[dy0:dy1, dx0:dx1, :] = np.where(candidate > dstMax, candidate, dstMax)

            dstMin = localMin[dy0:dy1, dx0:dx1, :]
            localMin[dy0:dy1, dx0:dx1, :] = np.where(candidate < dstMin, candidate, dstMin)

        localMax = np.where(localMax > 0, localMax, m)
        localMin = np.where(localMin < 255, localMin, m)

        riseMask = i > m + lam
        fallMask = m > i + lam

        result = m.copy()
        result = np.where(riseMask, np.minimum(i, localMax), result)
        result = np.where(fallMask, np.maximum(i, localMin), result)

        tmp = marker.newInstance(True)
        tmp.setByteArray(result.reshape(-1))
        return tmp

    @staticmethod
    def invoke(image: Image, marker: Image, se: FlatSE, lambda_: int) -> Image:
        return GLambdaLeveling().preprocess(image, marker, se, lambda_)
