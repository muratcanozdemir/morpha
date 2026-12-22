"""Border/interior pixel classification: two 64-colour histograms, one for interior pixels,
whose 4-neighbours share their colour, and one for border pixels, the rest and every pixel on
the edge of the image. Both are fractions of all the pixels, so the 128 values sum to 1.
The paper stores them scaled to 0..255, as its dLog distance expects.

References:

- Stehling, Nascimento and Falcao (2002), https://doi.org/10.1145/584792.584812
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireByteRange
from ..._numerics import fdiv_arr
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class BIC(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: list[float] = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.input)
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("BIC operates only on RGB color images")

        # Quantise to 4x4x4 = 64 colours, then classify each pixel by its 4-neighbours.
        pixels = self.input.getByteArray().reshape(ydim, xdim, cdim)
        q = pixels // 64
        colorIndex = q[:, :, 0] * 16 + q[:, :, 1] * 4 + q[:, :, 2]

        interior = np.zeros((ydim, xdim), dtype=bool)
        inner = colorIndex[1:-1, 1:-1]
        interior[1:-1, 1:-1] = (
            (inner == colorIndex[:-2, 1:-1])
            & (inner == colorIndex[2:, 1:-1])
            & (inner == colorIndex[1:-1, :-2])
            & (inner == colorIndex[1:-1, 2:])
        )

        output = np.empty(128, dtype=np.float64)
        output[:64] = np.bincount(colorIndex[interior], minlength=64)
        output[64:] = np.bincount(colorIndex[~interior], minlength=64)
        self.output = fdiv_arr(output, float(xdim * ydim)).tolist()

    @staticmethod
    def invoke(image: Image | np.ndarray) -> list[float]:
        return BIC().preprocess(image)
