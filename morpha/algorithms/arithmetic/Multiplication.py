"""Pixelwise product, saturating at 1."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class Multiplication(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.inputImage1: Image = UNSET
        self.inputImage2: Image = UNSET
        self.inputFields = "inputImage1,inputImage2"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.inputImage1.hasSameDimensionsAs(self.inputImage2):
            raise GlobalException("The arguments must have the same dimensions")

        if isinstance(self.inputImage1, DoubleImage) or isinstance(self.inputImage2, DoubleImage):
            self.output = DoubleImage(self.inputImage1, False)
        else:
            self.output = self.inputImage1.newInstance(False)

        with np.errstate(invalid="ignore"):
            x = self.inputImage1.getDoubleArray() * self.inputImage2.getDoubleArray()
        self.output.setDoubleArray(np.clip(x, 0.0, 1.0))

    @staticmethod
    def invoke(image1: AnyImage, image2: AnyImage) -> AnyImage:
        return Multiplication().preprocess(image1, image2)
