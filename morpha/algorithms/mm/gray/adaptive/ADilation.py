"""Adaptive dilation."""

from __future__ import annotations

import numpy as np

from ....._validate import requireSEGrid
from ....._numerics import DOUBLE_MAX_VALUE
from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .....util.se import FlatSE


class ADilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: list[list[FlatSE]] | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        requireSEGrid(self.se, self.input)
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        self.cdim = self.output.getCDim()
        if self.cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        self._executeGeneral()

    def _executeGeneral(self) -> None:
        """Every pixel has its own SE, so the coordinate lists are padded to the longest one and
        one coordinate slot is processed at a time across the whole image. NaN samples are skipped.
        """
        img = self.input.getDoubleArray().reshape(self.ydim, self.xdim)

        coordLists = [
            [self.se[x][y].getCoords() for y in range(self.ydim)] for x in range(self.xdim)
        ]
        maxCoords = max(
            (len(coordLists[x][y]) for x in range(self.xdim) for y in range(self.ydim)),
            default=0,
        )

        pxArr = np.zeros((self.ydim, self.xdim, maxCoords), dtype=np.int64)
        pyArr = np.zeros((self.ydim, self.xdim, maxCoords), dtype=np.int64)
        validK = np.zeros((self.ydim, self.xdim, maxCoords), dtype=bool)
        for x in range(self.xdim):
            for y in range(self.ydim):
                coords = coordLists[x][y]
                for k, p in enumerate(coords):
                    pxArr[y, x, k] = p.x
                    pyArr[y, x, k] = p.y
                    validK[y, x, k] = True

        X, Y = np.meshgrid(np.arange(self.xdim), np.arange(self.ydim))
        result = np.full((self.ydim, self.xdim), -DOUBLE_MAX_VALUE, dtype=np.float64)

        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(maxCoords):
                _x = X - pxArr[:, :, k]
                _y = Y - pyArr[:, :, k]
                inBounds = (_x >= 0) & (_x < self.xdim) & (_y >= 0) & (_y < self.ydim)
                validHere = inBounds & validK[:, :, k]
                cx = np.clip(_x, 0, self.xdim - 1)
                cy = np.clip(_y, 0, self.ydim - 1)
                v = img[cy, cx]
                candidate = np.where(validHere, v, -DOUBLE_MAX_VALUE)
                result = np.where(candidate > result, candidate, result)

            result = np.where(result > -DOUBLE_MAX_VALUE, result, img)
        self.output.setDoubleArray(result.reshape(-1))

    @staticmethod
    def invoke(image: Image, se: list[list[FlatSE]]) -> Image:
        return ADilation().preprocess(image, se)
