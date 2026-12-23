"""Removes the 8-connected foreground components that touch the edge of the image."""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....BooleanImage import BooleanImage
from .....Image import Image
from .....util.se import FlatSE
from .BReconstructionByDilation import BReconstructionByDilation


class BClearBorderObjects(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        ydim, xdim, cdim = self.input.getYDim(), self.input.getXDim(), self.input.getCDim()
        objects = BooleanImage(self.input, True)

        border = np.ones((ydim, xdim, cdim), dtype=bool)
        border[1:-1, 1:-1] = False
        marker = BooleanImage(xdim, ydim, cdim)
        marker.setBooleanArray(border.reshape(-1) & objects.getBooleanArray())

        touching = BReconstructionByDilation.invoke(marker, FlatSE.square(3), objects)
        self.output = self.input.newInstance(False)
        self.output.setBooleanArray(objects.getBooleanArray() & ~touching.getBooleanArray())

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return BClearBorderObjects().preprocess(image)
