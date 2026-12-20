"""Pixelwise ``a - b``, clipped to [0, 1]."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class Subtraction(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.inputImage1: Image | None = None
        self.inputImage2: Image | None = None
        self.inputFields = "inputImage1,inputImage2"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.inputImage1.hasSameDimensionsAs(self.inputImage2):
            raise GlobalException("Arguments must be of same dimensions!")

        if isinstance(self.inputImage1, DoubleImage) or isinstance(self.inputImage2, DoubleImage):
            self.output = DoubleImage(self.inputImage1, False)
        else:
            self.output = self.inputImage1.newInstance(False)

        with np.errstate(invalid="ignore"):
            x = self.inputImage1.getDoubleArray() - self.inputImage2.getDoubleArray()
        lo = np.where(x < 0.0, 0.0, x)
        self.output.setDoubleArray(np.where(lo < 1.0, lo, 1.0))

    @staticmethod
    def invoke(image1: Image, image2: Image) -> Image:
        return Subtraction().preprocess(image1, image2)
