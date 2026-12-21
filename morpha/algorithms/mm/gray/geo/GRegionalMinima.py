"""Regional minima: the regional maxima of the negated image, marked alike."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .GRegionalMaxima import regionalMaxima


class GRegionalMinima(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image | None = None
        self.output: Image | None = None
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = regionalMaxima(self.inputImage, -self.inputImage.getDoubleArray())

    @staticmethod
    def invoke(image: Image) -> Image:
        return GRegionalMinima().preprocess(image)
