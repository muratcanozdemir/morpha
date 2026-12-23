"""Fills holes: the background that no 4-connected path joins to the edge of the image."""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....BooleanImage import BooleanImage
from .....Image import Image
from .....util.se import FlatSE
from .BReconstructionByDilation import BReconstructionByDilation


class BFillHole(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        ydim, xdim, cdim = self.input.getYDim(), self.input.getXDim(), self.input.getCDim()
        background = BooleanImage(xdim, ydim, cdim)
        background.setBooleanArray(~self.input.getBooleanArray())

        border = np.ones((ydim, xdim, cdim), dtype=bool)
        border[1:-1, 1:-1] = False
        marker = BooleanImage(xdim, ydim, cdim)
        marker.setBooleanArray(border.reshape(-1) & background.getBooleanArray())

        outside = BReconstructionByDilation.invoke(marker, FlatSE.cross(3), background)
        self.output = self.input.newInstance(False)
        self.output.setBooleanArray(~outside.getBooleanArray())

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return BFillHole().preprocess(image)
