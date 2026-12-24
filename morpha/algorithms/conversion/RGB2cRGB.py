"""Chromaticity coordinates ``channel / (r + g + b)``; black maps to 0."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated


class RGB2cRGB(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input, False)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus RGB image")

        # fdiv(channel, s) with s == r+g+b: since r/g/b are each non-negative
        # bytes ([0, 255]), s == 0 implies r == g == b == 0, so the divisor
        # being zero always means the numerator is zero too -- exactly the
        # fdiv(0, 0) -> NaN case, never the Infinity one. That collapses to
        # a plain np.where without needing a general fdiv_arr.
        requireByteRange(self.input)
        rgb = self.input.getByteArray().reshape(ydim, xdim, cdim).astype(np.float64)
        s = rgb[:, :, 0] + rgb[:, :, 1] + rgb[:, :, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            crgb = rgb / s[:, :, None]
        crgb = np.where(s[:, :, None] == 0.0, 0.0, crgb)

        self.output.setDoubleArray(crgb.reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(r: int, g: int, b: int) -> list[float]:
        """The chromaticity of one pixel.

        Deprecated: use ``invoke`` on a 1 x 1 image.
        """
        s = float(r + g + b)
        return [r / s, g / s, b / s] if s != 0.0 else [0.0, 0.0, 0.0]

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2cRGB().preprocess(image)
