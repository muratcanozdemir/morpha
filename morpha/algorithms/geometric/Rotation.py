"""Rotate about the centre by an angle in degrees, enlarging the canvas to fit."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_cos, det_sin, round_half_up_arr
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class Rotation(Algorithm):
    NEAREST_NEIGHBOR = 0
    BILINEAR = 1

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.theta: float = UNSET
        self.interpolation: int = UNSET
        self.cdim = 0
        self.xdim = 0
        self.ydim = 0
        self.inputFields = "input,theta,interpolation"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim, xdim, ydim = self.input.getCDim(), self.input.getXDim(), self.input.getYDim()
        if self.interpolation not in (self.NEAREST_NEIGHBOR, self.BILINEAR):
            raise GlobalException("Unsupported interpolation type")
        if not math.isfinite(self.theta):
            raise GlobalException("The angle must be a finite number")
        # Whole turns go first, exactly: a huge angle would overflow in the product.
        theta = math.fmod(self.theta, 360.0) * math.pi / 180.0
        cos, sin = det_cos(theta), det_sin(theta)
        # The tolerance keeps rounding noise (cos 90 degrees = 6e-17) from adding a row.
        newX = math.ceil(xdim * abs(cos) + ydim * abs(sin) - 1e-9)
        newY = math.ceil(xdim * abs(sin) + ydim * abs(cos) - 1e-9)
        self.output = self.input.newInstance(newX, newY, cdim)
        X = np.arange(newX, dtype=np.float64)[None, :] - (newX - 1) / 2.0
        Y = np.arange(newY, dtype=np.float64)[:, None] - (newY - 1) / 2.0
        sx = X * cos + Y * sin + (xdim - 1) / 2.0
        sy = -X * sin + Y * cos + (ydim - 1) / 2.0
        img = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        valid = (sx > -0.5) & (sx < xdim - 0.5) & (sy > -0.5) & (sy < ydim - 0.5)
        sx, sy = np.clip(sx, 0, xdim - 1), np.clip(sy, 0, ydim - 1)
        if self.interpolation == self.NEAREST_NEIGHBOR:
            result = img[round_half_up_arr(sy), round_half_up_arr(sx), :]
        else:
            x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
            x1, y1 = np.minimum(x0 + 1, xdim - 1), np.minimum(y0 + 1, ydim - 1)
            a, b = (sx - x0)[:, :, None], (sy - y0)[:, :, None]
            result = (
                (1.0 - a) * (1.0 - b) * img[y0, x0]
                + a * (1.0 - b) * img[y0, x1]
                + (1.0 - a) * b * img[y1, x0]
                + a * b * img[y1, x1]
            )
        self.output.setDoubleArray(np.where(valid[:, :, None], result, 0.0).reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, theta: float, interpolation: int) -> AnyImage:
        return Rotation().preprocess(image, theta, interpolation)
