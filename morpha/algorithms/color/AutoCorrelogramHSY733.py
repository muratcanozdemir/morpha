"""Colour autocorrelogram of a quantised HSY image at distances 1, 3, 5 and 7.

References:

- Huang, Kumar, Mitra, Zhu and Zabih (1997), https://doi.org/10.1109/CVPR.1997.609412
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireByteRange, requireQuantisedHSY
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE


class AutoCorrelogramHSY733(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: list[float] = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        distances = [1, 3, 5, 7]

        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()

        requireByteRange(self.input)
        pixels = self.input.getByteArray().reshape(ydim, xdim, 3)
        requireQuantisedHSY(pixels, (7, 3, 3), "NonUniformHSY733")
        p0 = pixels[:, :, 0]
        p1 = pixels[:, :, 1]
        p2 = pixels[:, :, 2]
        colorIndex = p0 * 9 + p1 * 3 + p2

        histo = np.bincount(colorIndex.ravel(), minlength=63).astype(np.float64)

        X, Y = np.meshgrid(np.arange(xdim), np.arange(ydim))

        output = np.zeros((len(distances), 63), dtype=np.float64)
        for d, dist in enumerate(distances):
            se = FlatSE.hollowSquare(dist * 2 + 1)
            coords = se.getCoords()

            bin_counts = np.zeros(63, dtype=np.float64)
            for coord in coords:
                _X = X - coord.x
                _Y = Y - coord.y
                valid = (_X >= 0) & (_X < xdim) & (_Y >= 0) & (_Y < ydim)
                _Xc = np.clip(_X, 0, xdim - 1)
                _Yc = np.clip(_Y, 0, ydim - 1)
                match = valid & (p0[_Yc, _Xc] == p0) & (p1[_Yc, _Xc] == p1) & (p2[_Yc, _Xc] == p2)
                if np.any(match):
                    bin_counts += np.bincount(colorIndex[match], minlength=63)

            mask = histo > 0.0
            divided = np.zeros(63, dtype=np.float64)
            divided[mask] = bin_counts[mask] / (8 * dist * histo[mask])
            output[d] = np.where(mask, divided, bin_counts)

        self.output = output.reshape(-1).tolist()

    @staticmethod
    def invoke(image: Image | np.ndarray) -> list[float]:
        return AutoCorrelogramHSY733().preprocess(image)
