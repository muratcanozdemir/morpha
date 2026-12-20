"""Border/interior pixel classification: two 64-colour histograms, one for pixels whose
4-neighbours share their colour and one for the rest.

References:

- Stehling, Nascimento and Falcao (2002), https://doi.org/10.1145/584792.584812
"""

from __future__ import annotations

import numpy as np

from ..._validate import requireByteRange
from ..._numerics import fdiv_arr
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class BIC(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.output: list[float] | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.input)
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("BIC operates only on RGB color images")

        # Quantize to a 4x4x4 (64-colour) index, then classify each pixel
        # interior/border by comparing to its 4-neighbours -- out-of-bounds
        # neighbours are *skipped* (not mismatches), handled by
        # seeding each direction's match mask True and only overwriting the
        # rows/columns that do have a neighbour on that side.
        pixels = self.input.getByteArray().reshape(ydim, xdim, cdim)
        q = pixels // 64
        colorIndex = q[:, :, 0] * 16 + q[:, :, 1] * 4 + q[:, :, 2]

        match_up = np.ones((ydim, xdim), dtype=bool)
        match_up[1:, :] = colorIndex[1:, :] == colorIndex[:-1, :]

        match_down = np.ones((ydim, xdim), dtype=bool)
        match_down[:-1, :] = colorIndex[:-1, :] == colorIndex[1:, :]

        match_left = np.ones((ydim, xdim), dtype=bool)
        match_left[:, 1:] = colorIndex[:, 1:] == colorIndex[:, :-1]

        match_right = np.ones((ydim, xdim), dtype=bool)
        match_right[:, :-1] = colorIndex[:, :-1] == colorIndex[:, 1:]

        interior = match_up & match_down & match_left & match_right

        interiorPixels = int(np.count_nonzero(interior))
        borderPixels = int(np.count_nonzero(~interior))

        interior_counts = np.bincount(colorIndex[interior], minlength=64).astype(np.float64)
        border_counts = np.bincount(colorIndex[~interior], minlength=64).astype(np.float64)

        output = np.empty(128, dtype=np.float64)
        output[:64] = fdiv_arr(interior_counts, float(max(interiorPixels, 1)))
        output[64:] = fdiv_arr(border_counts, float(max(borderPixels, 1)))

        self.output = output.tolist()

    @staticmethod
    def invoke(image: Image) -> list[float]:
        return BIC().preprocess(image)
