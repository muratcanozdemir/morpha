"""``input - reconstruction(input - 1)``: non-zero on regional maxima."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from ....arithmetic.Subtraction import Subtraction
from ....arithmetic.SubtractionC import SubtractionC
from .FastGrayReconstruction import CONNEXITY8, FastGrayReconstruction

_BYTE_TO_DOUBLE = 0.00392156862745098


class GRegionalMaxima(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image | None = None
        self.output: Image | None = None
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        fMinusOne = SubtractionC.invoke(self.inputImage, _BYTE_TO_DOUBLE)

        fMinusOne = FastGrayReconstruction.invoke(fMinusOne, self.inputImage, CONNEXITY8, False)

        self.output = Subtraction.invoke(self.inputImage, fMinusOne)

    @staticmethod
    def invoke(image: Image) -> Image:
        return GRegionalMaxima().preprocess(image)
