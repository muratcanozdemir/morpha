"""Morphological median of two images. For the median filter of one image, see
``GMedianFilter``."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.Maximum import Maximum
from ...arithmetic.Minimum import Minimum
from .GDilation import GDilation
from .GErosion import GErosion


class GMedianImage(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input1: Image = UNSET
        self.input2: Image = UNSET
        self.inputFields = "input1, input2"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.input1.hasSameDimensionsAs(self.input2):
            raise GlobalException("The arguments must have the same dimensions")

        z = Minimum.invoke(self.input1, self.input2)
        w = Maximum.invoke(self.input1, self.input2)
        m = Minimum.invoke(self.input1, self.input2)
        se = FlatSE.square(3)
        while True:
            tmp = m
            z = GDilation.invoke(z, se)
            w = GErosion.invoke(w, se)
            m = Maximum.invoke(Minimum.invoke(z, w), tmp)
            if np.array_equal(m.getDoubleArray(), tmp.getDoubleArray(), equal_nan=True):
                break
        self.output = m

    @staticmethod
    def invoke(image: AnyImage, image2: AnyImage) -> AnyImage:
        return GMedianImage().preprocess(image, image2)
