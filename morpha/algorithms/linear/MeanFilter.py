"""Mean over a square window centred on each pixel, mirrored at the border."""

from __future__ import annotations

import warnings

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image
from ...util.se import NonFlatSE
from .Convolution import Convolution


class MeanFilter(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.inputImage: Image = UNSET
        self.size: int = UNSET
        self.inputFields = "inputImage,size"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.size < 3:
            self.size = 3
            warnings.warn("kernel size too small, increased to 3", stacklevel=2)
        if self.size % 2 == 0:
            self.size += 1
            warnings.warn(f"kernel size modified to odd size {self.size}", stacklevel=2)

        kernel = NonFlatSE.box(self.size, self.size, 1.0)
        self.output = Convolution.invoke(self.inputImage, kernel.reflection())

    @staticmethod
    def invoke(image: AnyImage, size: int) -> AnyImage:
        return MeanFilter().preprocess(image, size)
