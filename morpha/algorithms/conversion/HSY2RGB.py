"""HSY (hue, saturation, luma) to RGB; the inverse of ``RGB2HSY``."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import (
    det_cos,
    det_cos_arr,
    det_sin,
    det_sin_arr,
    fdiv,
    fdiv_arr,
    round_half_up,
    round_half_up_arr,
    trunc_int32,
    trunc_int32_arr,
)
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated

_PI_OVER_3 = math.pi / 3.0
_TWO_PI_OVER_3 = 2.0 * math.pi / 3.0


class HSY2RGB(Algorithm):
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

        self.output = ByteImage(self.input, False)

        hsy = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        H, S, Y = hsy[:, :, 0], hsy[:, :, 1], hsy[:, :, 2]

        H = H * math.pi * 2.0

        k = trunc_int32_arr(np.floor(H / _PI_OVER_3))
        Hstar = H - k * _PI_OVER_3
        C = fdiv_arr(math.sqrt(3.0) * S, 2.0 * det_sin_arr(_TWO_PI_OVER_3 - Hstar))

        C1 = C * det_cos_arr(H)
        C2 = -1.0 * C * det_sin_arr(H)

        R = 1.0 * Y + 0.701 * C1 + 0.2730866773266931 * C2
        G = 1.0 * Y - 0.299 * C1 - 0.3042635918629327 * C2
        B = 1.0 * Y - 0.299 * C1 + 0.8504369465163189 * C2

        rgb = np.empty((ydim, xdim, cdim), dtype=np.int64)
        rgb[:, :, 0] = trunc_int32_arr(round_half_up_arr(R * 255.0))
        rgb[:, :, 1] = trunc_int32_arr(round_half_up_arr(G * 255.0))
        rgb[:, :, 2] = trunc_int32_arr(round_half_up_arr(B * 255.0))
        rgb = np.clip(rgb, 0, 255)

        self.output.setByteArray(rgb.reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(H: float, S: float, Y: float) -> list[int]:
        """One HSY pixel in RGB.

        Deprecated: use ``invoke`` on a 1 x 1 image.
        """
        rgb = [0, 0, 0]

        H = H * math.pi * 2.0

        k = trunc_int32(math.floor(H / _PI_OVER_3))
        Hstar = H - k * _PI_OVER_3
        C = fdiv(math.sqrt(3.0) * S, 2.0 * det_sin(_TWO_PI_OVER_3 - Hstar))

        C1 = C * det_cos(H)
        C2 = -1.0 * C * det_sin(H)

        R = 1.0 * Y + 0.701 * C1 + 0.2730866773266931 * C2
        G = 1.0 * Y - 0.299 * C1 - 0.3042635918629327 * C2
        B = 1.0 * Y - 0.299 * C1 + 0.8504369465163189 * C2

        rgb[0] = trunc_int32(round_half_up(R * 255.0))
        if rgb[0] > 255:
            rgb[0] = 255
        elif rgb[0] < 0:
            rgb[0] = 0

        rgb[1] = trunc_int32(round_half_up(G * 255.0))
        if rgb[1] > 255:
            rgb[1] = 255
        elif rgb[1] < 0:
            rgb[1] = 0

        rgb[2] = trunc_int32(round_half_up(B * 255.0))
        if rgb[2] > 255:
            rgb[2] = 255
        elif rgb[2] < 0:
            rgb[2] = 0

        return rgb

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return HSY2RGB().preprocess(image)
