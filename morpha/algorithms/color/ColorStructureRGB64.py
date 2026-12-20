"""Colour structure descriptor over 64 RGB colours: for each colour, the fraction of 8x8
window positions that contain it.

References:

- Manjunath, Ohm, Vasudevan and Yamada (2001), https://doi.org/10.1109/76.927424
"""

from __future__ import annotations

import numpy as np

from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class ColorStructureRGB64(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.output: list[float] | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.input)
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("Why is the input not in color ?")
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        q = self.input.getByteArray().reshape(ydim, xdim, cdim) // 64
        colors = q[:, :, 0] * 16 + q[:, :, 1] * 4 + q[:, :, 2]
        # An 8x8 structuring window, shrunk if the image is smaller.
        wy, wx = min(8, ydim), min(8, xdim)
        counts = np.zeros(64)
        for color in np.unique(colors):
            integral = np.zeros((ydim + 1, xdim + 1), dtype=np.int64)
            integral[1:, 1:] = (colors == color).cumsum(axis=0).cumsum(axis=1)
            window = (
                integral[wy:, wx:]
                - integral[:-wy, wx:]
                - integral[wy:, :-wx]
                + integral[:-wy, :-wx]
            )
            counts[color] = np.count_nonzero(window)
        self.output = (counts / ((ydim - wy + 1) * (xdim - wx + 1))).tolist()

    @staticmethod
    def invoke(image: Image) -> list[float]:
        return ColorStructureRGB64().preprocess(image)
