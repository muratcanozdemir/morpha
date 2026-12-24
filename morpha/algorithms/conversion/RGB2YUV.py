"""RGB to YUV (BT.601)."""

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


class RGB2YUV(Algorithm):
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

        requireByteRange(self.input)
        rgb = self.input.getByteArray().reshape(ydim, xdim, cdim).astype(np.float64)
        N = rgb / 255.0
        rN, gN, bN = N[:, :, 0], N[:, :, 1], N[:, :, 2]

        yuv = np.empty((ydim, xdim, cdim), dtype=np.float64)
        yuv[:, :, 0] = 0.299 * rN + 0.587 * gN + 0.114 * bN
        yuv[:, :, 1] = -0.147 * rN - 0.289 * gN + 0.436 * bN
        yuv[:, :, 2] = 0.615 * rN - 0.515 * gN - 0.1 * bN

        self.output.setDoubleArray(yuv.reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(r: int, g: int, b: int) -> list[float]:
        """One RGB pixel in YUV.

        Deprecated: use ``invoke`` on a 1 x 1 image.
        """
        rN = r / 255.0
        gN = g / 255.0
        bN = b / 255.0

        return [
            0.299 * rN + 0.587 * gN + 0.114 * bN,
            -0.147 * rN - 0.289 * gN + 0.436 * bN,
            0.615 * rN - 0.515 * gN - 0.1 * bN,
        ]

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2YUV().preprocess(image)
