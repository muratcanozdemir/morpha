"""(angle, distance) Hough accumulator in which each edge pixel votes only along its gradient
direction.
"""

from __future__ import annotations

import numpy as np

from ..._numerics import det_cos_arr, det_sin_arr, round_half_up_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...Image import Image
from ..linear.Sobel import Sobel


class HoughTransformLine2(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.inputFields = "input,"
        self.outputFields = "output"

    def execute(self) -> None:
        diag = self.input.getDiagonal()
        self.output = ByteImage(180, 2 * diag, self.input.getCDim())
        self.output.fill(0)

        edges = Sobel.invoke(self.input, 2, True)

        theta = Sobel.invoke(self.input, 3, False)

        out_xdim = self.output.getXDim()
        out_ydim = self.output.getYDim()

        xdim = edges.getXDim()
        ydim = edges.getYDim()
        cdim = edges.getCDim()
        edge_pixels = edges.getByteArray().reshape(ydim, xdim, cdim)
        theta_pixels = theta.getDoubleArray().reshape(ydim, xdim, cdim)

        X, Y = np.meshgrid(np.arange(xdim, dtype=np.float64), np.arange(ydim, dtype=np.float64))

        full = np.zeros((out_ydim, out_xdim, cdim), dtype=np.int64)
        for c in range(cdim):
            mask = edge_pixels[:, :, c] != 0
            if not mask.any():
                continue
            xs = X[mask]
            ys = Y[mask]
            phi = theta_pixels[:, :, c][mask]

            phi2 = np.where(phi < 0.0, phi + 3.141592653589793, phi)
            r = xs * det_cos_arr(phi2) + ys * det_sin_arr(phi2)
            col_idx = round_half_up_arr(phi2 * (180.0 / 3.141592653589793))
            # 180 degrees is the same line as 0 degrees with the opposite sign of r.
            wrapped = col_idx >= out_xdim
            r = np.where(wrapped, -r, r)
            col_idx = np.where(wrapped, 0, col_idx)
            row_idx = np.clip(round_half_up_arr(r) + diag, 0, out_ydim - 1)
            flat = row_idx * out_xdim + col_idx
            counts = np.bincount(flat, minlength=out_xdim * out_ydim)
            full[:, :, c] = counts.reshape(out_ydim, out_xdim)

        full = np.minimum(full, 255)
        self.output.setByteArray(full.reshape(-1))

    @staticmethod
    def invoke(image: Image) -> Image:
        return HoughTransformLine2().preprocess(image)
