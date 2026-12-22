"""Convex hull of the foreground of a mono-channel image, as an outline or filled."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ...util.Tools import Tools
from ..mm.binary.BInternGradient import BInternGradient
from ..mm.binary.geo.BFillHole import BFillHole
from ._quickhull import quickhull


class ConvexHull(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.filled: bool = UNSET
        self.inputFields = "input, filled"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        self.output = BooleanImage(self.input, False)
        border = BInternGradient.invoke(self.input, FlatSE.square(3), False)
        mask = border.getBooleanArray().reshape(self.input.getYDim(), self.input.getXDim())
        hull = quickhull([Point(int(x), int(y)) for y, x in zip(*np.nonzero(mask))])
        for i in range(len(hull)):
            for pt in Tools.drawLine(hull[i], hull[(i + 1) % len(hull)]):
                self.output.setXYBoolean(pt.x, pt.y, True)
        if self.filled:
            self.output = BFillHole.invoke(self.output)

    @staticmethod
    def invoke(image: AnyImage, filled: bool) -> AnyImage:
        return ConvexHull().preprocess(image, filled)
