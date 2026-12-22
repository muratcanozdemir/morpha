"""(angle, distance) Hough accumulator over morphological-gradient edge pixels.

References:

- Duda and Hart (1972), https://doi.org/10.1145/361237.361242
"""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_cos_arr, det_sin_arr, round_half_up_arr
from ...Algorithm import Algorithm
from ...Image import Image
from ...IntegerImage import IntegerImage
from ...util.se import FlatSE
from ..mm.gray.GExternGradient import GExternGradient


class HoughTransformLine(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        diag = self.input.getDiagonal()
        self.output = IntegerImage(180, 2 * diag, self.input.getCDim())
        self.output.fill(0)

        edges = GExternGradient.invoke(self.input, FlatSE.square(3))

        phi2_arr = np.arange(180) * (math.pi / 180.0)
        cos_arr = det_cos_arr(phi2_arr)
        sin_arr = det_sin_arr(phi2_arr)

        out_xdim = self.output.getXDim()
        out_ydim = self.output.getYDim()
        col_idx = np.arange(out_xdim)

        xdim = edges.getXDim()
        ydim = edges.getYDim()
        cdim = edges.getCDim()
        pixels = edges.getByteArray().reshape(ydim, xdim, cdim)

        X, Y = np.meshgrid(np.arange(xdim, dtype=np.float64), np.arange(ydim, dtype=np.float64))

        full = np.zeros((out_ydim, out_xdim, cdim), dtype=np.int64)
        for c in range(cdim):
            mask = pixels[:, :, c] != 0
            if not mask.any():
                continue
            xs = X[mask]
            ys = Y[mask]

            r = xs[:, None] * cos_arr[None, :] + ys[:, None] * sin_arr[None, :]
            row_idx = np.clip(round_half_up_arr(r) + diag, 0, out_ydim - 1)
            col_idx_full = np.broadcast_to(col_idx, r.shape)

            flat = row_idx.ravel() * out_xdim + col_idx_full.ravel()
            counts = np.bincount(flat, minlength=out_xdim * out_ydim)
            full[:, :, c] = counts.reshape(out_ydim, out_xdim)

        self.output.setIntArray(full.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return HoughTransformLine().preprocess(image)
