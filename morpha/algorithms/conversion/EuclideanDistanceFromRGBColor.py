"""Euclidean RGB distance from a reference colour, scaled to [0, 1], optionally passed through
a sigmoid.
"""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_exp_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class EuclideanDistanceFromRGBColor(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.red: float = UNSET
        self.green: float = UNSET
        self.blue: float = UNSET
        self.output: Image = UNSET
        self.nonlinear: bool = UNSET
        self.inputFields = "input, red, green, blue, nonlinear"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input.getXDim(), self.input.getYDim(), 1)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus RGB image")

        rgb = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        e0 = rgb[:, :, 0] - self.red
        d0 = e0 * e0
        e1 = rgb[:, :, 1] - self.green
        d1 = e1 * e1
        e2 = rgb[:, :, 2] - self.blue
        d2 = e2 * e2
        distance = np.sqrt(d0 + d1 + d2) / math.sqrt(3.0)
        if self.nonlinear:
            with np.errstate(over="ignore"):
                distance = 1.0 / (1.0 + det_exp_arr(-5.0 * (distance - 0.5)))

        self.output.setDoubleArray(distance.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, red: float, green: float, blue: float, nonlinear: bool) -> AnyImage:
        return EuclideanDistanceFromRGBColor().preprocess(image, red, green, blue, nonlinear)
