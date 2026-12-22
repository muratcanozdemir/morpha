"""Per-pixel vector maximum under a given ``AlgebraicOrdering``."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.ordering import AlgebraicOrdering


class VectorialMaximum(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input1: Image = UNSET
        self.input2: Image = UNSET
        self.or_: AlgebraicOrdering = UNSET
        self.inputFields = "input1,input2,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.input1.hasSameDimensionsAs(self.input2):
            raise GlobalException("The arguments must have the same dimensions")

        if isinstance(self.input1, DoubleImage) or isinstance(self.input2, DoubleImage):
            self.output = DoubleImage(self.input1, False)
        else:
            self.output = self.input1.newInstance(False)
        for x in range(self.output.getXDim()):
            for y in range(self.output.getYDim()):
                p1 = self.input1.getVXYDouble(x, y)
                p2 = self.input2.getVXYDouble(x, y)
                self.output.setVXYDouble(x, y, self.or_.max(p1, p2))

    @staticmethod
    def invoke(image1: AnyImage, image2: AnyImage, or_: AlgebraicOrdering) -> AnyImage:
        return VectorialMaximum().preprocess(image1, image2, or_)
