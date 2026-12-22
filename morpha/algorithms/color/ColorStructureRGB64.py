"""Colour structure descriptor over 64 RGB colours: for each colour, the fraction of window
positions that contain it. The window holds 8x8 samples; on large images it spreads, taking
every 2nd, 4th, ... pixel.

References:

- Manjunath, Ohm, Vasudevan and Yamada (2001), https://doi.org/10.1109/76.927424
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class ColorStructureRGB64(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: list[float] = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.input)
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        q = self.input.getByteArray().reshape(ydim, xdim, cdim) // 64
        # The subsampling factor of equation 8 of the paper.
        step = 1
        while (2 * step) * (2 * step) << 15 <= xdim * ydim:  # exact, without logarithms
            step *= 2
        colors = (q[:, :, 0] * 16 + q[:, :, 1] * 4 + q[:, :, 2])[::step, ::step]
        ydim, xdim = colors.shape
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
    def invoke(image: Image | np.ndarray) -> list[float]:
        return ColorStructureRGB64().preprocess(image)
