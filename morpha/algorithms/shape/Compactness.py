"""``perimeter^2 / area``."""

from __future__ import annotations

from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ...util.Tools import Tools
from ..mm.binary.BInternGradient import BInternGradient


class Compactness(Algorithm):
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

        borderImage = BInternGradient.invoke(self.input, FlatSE.square(3), False)

        perimeter = Tools.volume(borderImage, 0)
        area = Tools.volume(self.input, 0)

        self.output = fdiv(perimeter * perimeter, area)

    @staticmethod
    def invoke(img: Image) -> float:
        requireForeground(img)
        return Compactness().preprocess(img)
