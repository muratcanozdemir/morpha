"""Pixelwise absolute value."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image


class Absolute(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.inputImage.newInstance(False)

        self.output.setDoubleArray(np.abs(self.inputImage.getDoubleArray()))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return Absolute().preprocess(image)
