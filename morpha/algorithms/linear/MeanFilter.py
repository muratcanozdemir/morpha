"""Box filter."""

from __future__ import annotations

import warnings

from ...Algorithm import Algorithm
from ...Image import Image
from ...util.se import NonFlatSE
from .Convolution import Convolution


class MeanFilter(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.inputImage: Image | None = None
        self.size: int | None = None
        self.inputFields = "inputImage,size"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.size < 3:
            self.size = 3
            warnings.warn("kernel size too small, increased to 3", stacklevel=2)

        kernel = NonFlatSE.box(self.size, self.size, 1.0)
        self.output = Convolution.invoke(self.inputImage, kernel.reflection())

    @staticmethod
    def invoke(image: Image, size: int) -> Image:
        return MeanFilter().preprocess(image, size)
