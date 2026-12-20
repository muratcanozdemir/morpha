"""Add a constant to every pixel, saturating at 1."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...Image import Image


class AdditionC(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image | None = None
        self.output: Image | None = None
        self.constant: float | None = None
        self.inputFields = "inputImage,constant"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.inputImage.newInstance(False)

        with np.errstate(invalid="ignore"):
            x = self.inputImage.getDoubleArray() + self.constant
        self.output.setDoubleArray(np.where(x < 1.0, x, 1.0))

    @staticmethod
    def invoke(image: Image, constant: float) -> Image:
        return AdditionC().preprocess(image, constant)
