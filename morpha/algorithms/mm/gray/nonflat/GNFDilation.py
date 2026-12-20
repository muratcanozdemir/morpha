"""Non-flat dilation."""

from __future__ import annotations

import numpy as np

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import NonFlatSE
from .._flat import shifted_extremum


class GNFDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: NonFlatSE | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        image = self.input.getDoubleArray().reshape(
            self.input.getYDim(), self.input.getXDim(), self.input.getCDim()
        )
        terms = (
            (p.x, p.y, self.se.getXYDouble(p.x + self.se.center.x, p.y + self.se.center.y))
            for p in self.se.getCoords()
        )
        self.output.setDoubleArray(shifted_extremum(image, terms, np.fmax).reshape(-1))

    @staticmethod
    def invoke(image: Image, se: NonFlatSE) -> Image:
        return GNFDilation().preprocess(image, se)
