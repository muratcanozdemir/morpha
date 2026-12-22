"""Flat grey-level erosion."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from ._flat import shifted_extremum


class GErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        self.se = self.se.reflection()
        image = self.input.getDoubleArray().reshape(
            self.input.getYDim(), self.input.getXDim(), self.input.getCDim()
        )
        # A box is the composition of its two lines.
        parts = [self.se.getHLine(), self.se.getVLine()] if self.se.BOX else [self.se]
        for part in parts:
            image = shifted_extremum(image, ((p.x, p.y, 0.0) for p in part.getCoords()), np.fmin)
        self.output.setDoubleArray(image.reshape(-1))

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GErosion().preprocess(image, se)
