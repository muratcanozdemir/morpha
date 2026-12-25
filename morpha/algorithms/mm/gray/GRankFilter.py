"""Rank filter over a structuring element; image borders are replicated."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE


# The samples ranked at once: 8 MB of them.
_SAMPLES = 1 << 20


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

        # The image with its border replicated as far as the element reaches,
        # so that the samples at each offset are one slice of it.
        left = max([0] + [p.x for p in coords])
        right = max([0] + [-p.x for p in coords])
        top = max([0] + [p.y for p in coords])
        bottom = max([0] + [-p.y for p in coords])
        padded = np.pad(img, ((top, bottom), (left, right), (0, 0)), mode="edge")

        # A band of rows at a time: the samples of the whole image at once would
        # be one copy of it for every element of the structuring element.
        band = max(1, _SAMPLES // (len(coords) * self.xdim * self.cdim))
        result = np.empty_like(img)
        for first in range(0, self.ydim, band):
            rows = result[first : first + band]
            stack = np.empty((len(coords), *rows.shape), dtype=np.float64)
            for i, p in enumerate(coords):
                x, y = left - p.x, top - p.y + first
                stack[i] = padded[y : y + len(rows), x : x + self.xdim]
            stack.partition(rank, axis=0)
            rows[...] = stack[rank]
        return result

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, rank: int) -> AnyImage:
        return GRankFilter().preprocess(image, se, rank)
