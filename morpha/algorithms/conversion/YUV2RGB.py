"""YUV (BT.601) to RGB."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import round_half_up, round_half_up_arr, trunc_int32_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated


class YUV2RGB(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = ByteImage(self.input, False)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus YUV image")

        yuv = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        Y, U, V = yuv[:, :, 0], yuv[:, :, 1], yuv[:, :, 2]

        rgb = np.empty((ydim, xdim, cdim), dtype=np.int64)
        rgb[:, :, 0] = trunc_int32_arr(round_half_up_arr((Y + 1.14 * V) * 255.0))
        rgb[:, :, 1] = trunc_int32_arr(round_half_up_arr((Y - 0.395 * U - 0.581 * V) * 255.0))
        rgb[:, :, 2] = trunc_int32_arr(round_half_up_arr((Y + 2.032 * U) * 255.0))
        rgb = np.clip(rgb, 0, 255)

        self.output.setByteArray(rgb.reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(Y: float, U: float, V: float) -> list[int]:
        """One YUV pixel in RGB.

        Deprecated: use ``invoke`` on a 1 x 1 image.
        """
        rgb = (Y + 1.14 * V, Y - 0.395 * U - 0.581 * V, Y + 2.032 * U)
        return [max(0, min(255, round_half_up(v * 255.0))) for v in rgb]

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return YUV2RGB().preprocess(image)
