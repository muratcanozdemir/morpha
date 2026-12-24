"""Quantise a byte HSY image into 7 non-uniform hues and 3 levels of saturation and luma."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import trunc_int32_arr
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class NonUniformHSY733(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")

        requireByteRange(self.input)
        self.output = self.input.newInstance(True)

        # The 7 hue conditions are exhaustive: each upper bound is the next lower bound, and the
        # first covers everything outside [22, 330].
        hsi = self.input.getByteArray().reshape(ydim, xdim, cdim)
        h, s, i = hsi[:, :, 0].astype(np.float64), hsi[:, :, 1], hsi[:, :, 2]

        sOut = trunc_int32_arr(np.floor(s / 86.0))
        iOut = trunc_int32_arr(np.floor(i / 86.0))

        hScaled = trunc_int32_arr(np.floor(h * 1.411764705882353))
        hOut = np.select(
            [
                (hScaled >= 330) | (hScaled <= 22),
                (hScaled >= 22) & (hScaled <= 45),
                (hScaled >= 45) & (hScaled <= 70),
                (hScaled >= 70) & (hScaled <= 155),
                (hScaled >= 155) & (hScaled <= 186),
                (hScaled >= 186) & (hScaled <= 278),
                (hScaled >= 278) & (hScaled <= 330),
            ],
            [0, 1, 2, 3, 4, 5, 6],
            default=hScaled,
        )

        out = np.empty((ydim, xdim, cdim), dtype=np.int64)
        out[:, :, 0], out[:, :, 1], out[:, :, 2] = hOut, sOut, iOut
        self.output.setByteArray(out.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return NonUniformHSY733().preprocess(image)
