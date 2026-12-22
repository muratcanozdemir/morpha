"""Circular distance of each hue from a reference hue, scaled to [0, 1]."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class Hue2Distance(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.refHue: float = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, refHue"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input.getXDim(), self.input.getYDim(), 1)

        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("The input must be a greyscale hue image")

        hue = self.input.getDoubleArray()
        a = np.abs(self.refHue - hue)
        self.output.setDoubleArray(2.0 * np.where(a <= 0.5, a, 1.0 - a))

    @staticmethod
    def invoke(image: AnyImage, refHue: float) -> AnyImage:
        return Hue2Distance().preprocess(image, refHue)
