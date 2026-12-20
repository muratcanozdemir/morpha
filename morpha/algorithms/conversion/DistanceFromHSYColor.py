"""Distance of each HSY pixel from a reference colour. Hue distance dominates for saturated
pixels and luma distance for greyish ones.
"""

from __future__ import annotations

import numpy as np

from ..._numerics import det_exp_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from .RGB2HSY import RGB2HSY


class DistanceFromHSYColor(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.red: float | None = None
        self.green: float | None = None
        self.blue: float | None = None
        self.output: Image | None = None
        self.nonlinear: bool | None = None
        self.inputFields = "input, red, green, blue"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input.getXDim(), self.input.getYDim(), 1)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus color HSY image")

        ref = RGB2HSY.convert(self.red, self.green, self.blue)

        hsl = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        h, s, l = hsl[:, :, 0], hsl[:, :, 1], hsl[:, :, 2]

        a = np.abs(ref[0] - h)
        hueDist = np.where(a <= 0.5, a, 1.0 - a)
        lumDist = np.abs(l - ref[2])
        with np.errstate(over="ignore"):
            sigma = 1.0 / (1.0 + det_exp_arr(-10.0 * (s - 0.35)))
        blend = hueDist * (1.0 - sigma) + lumDist * sigma

        distance = np.where((l <= 0.1) | (s <= 0.1), 1.0, blend)
        self.output.setDoubleArray(distance.reshape(-1))

    @staticmethod
    def invoke(image: Image, red: float, green: float, blue: float) -> Image:
        return DistanceFromHSYColor().preprocess(image, red, green, blue)
