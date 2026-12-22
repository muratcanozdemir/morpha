"""Euclidean distance of each pixel from a reference colour in L*a*b*, on the byte scale
(L times 2.55, a and b plus 128) divided by 255.
"""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from .RGB2XYZ import RGB2XYZ
from .XYZ2LAB import XYZ2LAB


class EuclideanDistanceFromLABColor(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.red: float = UNSET
        self.green: float = UNSET
        self.blue: float = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, red, green, blue"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input.getXDim(), self.input.getYDim(), 1)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus RGB image")

        # Neither side is rounded, so a pixel of the reference colour is at distance 0.
        q = XYZ2LAB.convert(
            *RGB2XYZ.convert(self.red * 255.0, self.green * 255.0, self.blue * 255.0)
        )
        q = [q[0] * 2.55 / 255.0, (q[1] + 128.0) / 255.0, (q[2] + 128.0) / 255.0]

        lab = XYZ2LAB.invoke(RGB2XYZ.invoke(self.input))
        p = lab.getDoubleArray().reshape(ydim, xdim, cdim)
        e0 = p[:, :, 0] * 2.55 / 255.0 - q[0]
        d0 = e0 * e0
        e1 = (p[:, :, 1] + 128.0) / 255.0 - q[1]
        d1 = e1 * e1
        e2 = (p[:, :, 2] + 128.0) / 255.0 - q[2]
        d2 = e2 * e2
        distance = np.sqrt(d0 + d1 + d2) / math.sqrt(3.0)

        self.output.setDoubleArray(distance.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, red: float, green: float, blue: float) -> AnyImage:
        return EuclideanDistanceFromLABColor().preprocess(image, red, green, blue)
