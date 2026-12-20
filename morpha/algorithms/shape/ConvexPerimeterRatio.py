"""Convex hull perimeter over shape perimeter."""

from __future__ import annotations

from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ...util.Tools import Tools
from ..geometric.ConvexHull import ConvexHull
from ..mm.binary.BInternGradient import BInternGradient


class ConvexPerimeterRatio(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Sorry, only grayscale images for now...")

        borders = BInternGradient.invoke(self.input, FlatSE.square(3), False)
        perimeter = Tools.volume(borders, 0)

        self.input = ConvexHull.invoke(self.input, True)

        borders = BInternGradient.invoke(self.input, FlatSE.square(3), False)
        convexPerimeter = Tools.volume(borders, 0)

        self.output = fdiv(convexPerimeter, perimeter)

    @staticmethod
    def invoke(img: Image) -> float:
        requireForeground(img)
        return ConvexPerimeterRatio().preprocess(img)
