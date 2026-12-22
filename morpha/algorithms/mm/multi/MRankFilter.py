"""Vector rank filter; image borders are replicated."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.ordering import Ordering
from ....util.se import FlatSE


class MRankFilter(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.rank: int = UNSET
        self.or_: Ordering = UNSET
        self.inputFields = "input,se,or_,rank"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self._pixelArray: list = UNSET

    def execute(self) -> None:
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        if self.rank < 0 or self.rank > len(self.se.getCoords()) - 1:
            raise GlobalException("Invalid rank value")

        coords = self.se.getCoords()
        self._pixelArray = [None] * len(coords)
        for x in range(self.xdim):
            for y in range(self.ydim):
                value = self._getRank(self.input, x, y, coords, self.rank)
                self.output.setVXYDouble(x, y, value)

    def _getRank(self, img: Image, x: int, y: int, coords, rank: int):
        index = 0
        for p in coords:
            _x = x - p.x
            _y = y - p.y
            if _x < 0:
                _x = 0
            if _y < 0:
                _y = 0
            if _x >= self.xdim:
                _x = self.xdim - 1
            if _y >= self.ydim:
                _y = self.ydim - 1
            self._pixelArray[index] = img.getVXYDouble(_x, _y)
            index += 1
        return self.or_.rank(self._pixelArray, rank) if index > 0 else img.getVXYDouble(x, y)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, or_: Ordering, rank: int) -> AnyImage:
        return MRankFilter().preprocess(image, se, or_, rank)
