"""RGB to HSY: hue as a fraction of a turn, saturation ``max - min``, BT.601 luma."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_acos, det_acos_arr, fdiv, fdiv_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image

TWO_PI = math.tau


class RGB2HSY(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")

        self.output = DoubleImage(self.input, False)

        rgb = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        y_ = 0.299 * r + 0.587 * g + 0.114 * b

        C1 = r - 0.5 * g - 0.5 * b
        C2 = -math.sqrt(3.0) / 2.0 * g + math.sqrt(3.0) / 2.0 * b
        C = np.sqrt(C1 * C1 + C2 * C2)

        ratio = fdiv_arr(C1, C)
        hue = np.select(
            [C == 0.0, C2 <= 0.0, C2 > 0.0],
            [0.0, det_acos_arr(ratio), TWO_PI - det_acos_arr(ratio)],
        )
        hue = hue / TWO_PI

        sat = np.maximum(r, np.maximum(g, b)) - np.minimum(r, np.minimum(g, b))

        hsy = np.empty((ydim, xdim, cdim), dtype=np.float64)
        hsy[:, :, 0], hsy[:, :, 1], hsy[:, :, 2] = hue, sat, y_
        self.output.setDoubleArray(hsy.reshape(-1))

    @staticmethod
    def convert(r: float, g: float, b: float) -> list[float]:
        hsy = [0.0, 0.0, 0.0]

        hsy[2] = 0.299 * r + 0.587 * g + 0.114 * b

        C1 = r - 0.5 * g - 0.5 * b
        C2 = -math.sqrt(3.0) / 2.0 * g + math.sqrt(3.0) / 2.0 * b

        C = math.sqrt(C1 * C1 + C2 * C2)
        if C <= 0.0 and C >= 0.0:
            hsy[0] = 0.0
        elif C != 0.0 and C2 <= 0.0:
            hsy[0] = det_acos(fdiv(C1, C))
        elif C != 0.0 and C2 > 0.0:
            hsy[0] = TWO_PI - det_acos(fdiv(C1, C))

        hsy[1] = max(r, max(g, b)) - min(r, min(g, b))

        hsy[0] /= TWO_PI

        return hsy

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2HSY().preprocess(image)
