"""Vector dilation; image borders are replicated."""

from __future__ import annotations

from ....Algorithm import Algorithm
from ....Image import Image
from ._kernel import vector_extremum
from ....util.ordering import Ordering
from ....util.se import FlatSE


class MDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.or_: Ordering | None = None
        self.inputFields = "input,se,or_"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self._pixelArray: list | None = None

    def execute(self) -> None:
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()

        if not self.se.BOX:
            self._pass(self.input, self.output, self.se.getCoords())
            return

        hline = self.se.getHLine()
        vline = self.se.getVLine()
        tmp = self.input.newInstance(False)

        self._pass(self.input, tmp, hline.getCoords())
        self._pass(tmp, self.output, vline.getCoords())

    def _pass(self, source: Image, target: Image, coords) -> None:
        offsets = [(-p.x, -p.y) for p in coords]
        if vector_extremum(source, target, offsets, self.or_, maximum=True):
            return
        self._pixelArray = [None] * len(coords)
        for x in range(self.xdim):
            for y in range(self.ydim):
                target.setVXYDouble(x, y, self._getMax(source, x, y, coords))

    def _getMax(self, img: Image, x: int, y: int, coords):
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
        return self.or_.max(self._pixelArray) if index > 0 else img.getVXYDouble(x, y)

    @staticmethod
    def invoke(image: Image, se: FlatSE, or_: Ordering) -> Image:
        return MDilation().preprocess(image, se, or_)
