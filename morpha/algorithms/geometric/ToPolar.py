"""Resample into polar coordinates about the centre."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_cos_arr, det_sin_arr, trunc_div, trunc_int32_arr
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class ToPolar(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()

        diagonal = trunc_div(self.input.getDiagonal(), 2)

        if diagonal < 1:
            raise GlobalException("The image is too small for polar coordinates")

        self.output = self.input.newInstance(360, diagonal, cdim)

        # Pure per-(theta,rho) gather: the sample coordinate depends only on (theta, rho), not
        # on the channel or the pixel data, so it's built once as a (diagonal, 360) grid --
        # matching the output's own [rho(y)][theta(x)][c] storage order -- then reused for
        # every channel via a single fancy-indexed gather. ``Tools.degree2radian`` is
        # handled inline.
        thetaIdx = np.arange(360, dtype=np.float64)
        rhoIdx = np.arange(diagonal, dtype=np.float64)

        rad = thetaIdx * math.pi / 180.0
        cosT = det_cos_arr(rad)
        sinT = det_sin_arr(rad)

        x = rhoIdx[:, None] * cosT[None, :] + trunc_div(xdim, 2)
        y = rhoIdx[:, None] * sinT[None, :] + trunc_div(ydim, 2)

        x = np.minimum(x, xdim - 1)
        y = np.minimum(y, ydim - 1)

        x = np.maximum(x, 0.0)
        y = np.maximum(y, 0.0)

        # The nearest pixel. Rounding noise is snapped first: cos(270 degrees) is not quite 0.
        xi = trunc_int32_arr(np.floor(np.round(x, 9) + 0.5))
        yi = trunc_int32_arr(np.floor(np.round(y, 9) + 0.5))

        img = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        gathered = img[yi, xi, :]
        self.output.setDoubleArray(gathered.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return ToPolar().preprocess(image)
