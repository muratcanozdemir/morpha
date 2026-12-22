"""Rank filter over a structuring element; image borders are replicated."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE


class GRankFilter(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.rank: int = UNSET
        self.inputFields = "input,se,rank"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        self.cdim = self.output.getCDim()

        if self.rank < 0 or self.rank > len(self.se.getCoords()) - 1:
            raise GlobalException("Invalid rank value")

        result = self._vectorizedRank(self.input.getDoubleArray(), self.se.getCoords(), self.rank)
        self.output.setDoubleArray(result.reshape(-1))

    def _vectorizedRank(self, img: np.ndarray, coords, rank: int) -> np.ndarray:
        img = img.reshape(self.ydim, self.xdim, self.cdim)
        X, Y = np.meshgrid(np.arange(self.xdim), np.arange(self.ydim))

        stack = np.empty((len(coords), self.ydim, self.xdim, self.cdim), dtype=np.float64)
        for i, p in enumerate(coords):
            cx = np.clip(X - p.x, 0, self.xdim - 1)
            cy = np.clip(Y - p.y, 0, self.ydim - 1)
            stack[i] = img[cy, cx, :]

        stack.sort(axis=0)
        return stack[rank]

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, rank: int) -> AnyImage:
        return GRankFilter().preprocess(image, se, rank)
