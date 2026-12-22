"""Vector dilation; samples outside the image are ignored."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ._kernel import vector_extremum
from ....util.ordering import Ordering
from ....util.se import FlatSE


class MDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.or_: Ordering = UNSET
        self.inputFields = "input,se,or_"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0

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
        for x in range(self.xdim):
            for y in range(self.ydim):
                target.setVXYDouble(x, y, self._getMax(source, x, y, coords))

    def _getMax(self, img: Image, x: int, y: int, coords):
        samples = [
            img.getVXYDouble(x - p.x, y - p.y)
            for p in coords
            if 0 <= x - p.x < self.xdim and 0 <= y - p.y < self.ydim
        ]
        return self.or_.max(samples) if samples else img.getVXYDouble(x, y)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, or_: Ordering) -> AnyImage:
        return MDilation().preprocess(image, se, or_)
