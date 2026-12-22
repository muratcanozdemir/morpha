"""Subtract a constant from every pixel, saturating at 0."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image


class SubtractionC(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.output: Image = UNSET
        self.constant: float = UNSET
        self.inputFields = "inputImage,constant"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.inputImage.newInstance(False)

        with np.errstate(invalid="ignore"):
            x = self.inputImage.getDoubleArray() - self.constant
        self.output.setDoubleArray(np.clip(x, 0.0, 1.0))

    @staticmethod
    def invoke(image: AnyImage, constant: float) -> AnyImage:
        return SubtractionC().preprocess(image, constant)
