"""Pixelwise maximum."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class Maximum(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input1: Image | None = None
        self.input2: Image | None = None
        self.inputFields = "input1,input2"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.input1.hasSameDimensionsAs(self.input2):
            raise GlobalException("The arguments must have the same dimensions")

        if isinstance(self.input1, DoubleImage) or isinstance(self.input2, DoubleImage):
            self.output = DoubleImage(self.input1, False)
        else:
            self.output = self.input1.newInstance(False)

        p1 = self.input1.getDoubleArray()
        p2 = self.input2.getDoubleArray()
        self.output.setDoubleArray(np.where(p2 > p1, p2, p1))

    @staticmethod
    def invoke(image1: Image, image2: Image) -> Image:
        return Maximum().preprocess(image1, image2)
