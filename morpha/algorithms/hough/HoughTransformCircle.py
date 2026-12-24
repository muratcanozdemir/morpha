"""Gradient-direction Hough accumulator for circle centres."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_cos_arr, det_sin_arr, round_half_up_arr
from ..._validate import requireNoNaN
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...Image import Image
from ..linear.Sobel import Sobel


class HoughTransformCircle(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        requireNoNaN(self.input)
        self.output = ByteImage(self.input, False)
        self.output.fill(0)

        edges = Sobel.invoke(self.input, 2, True)

        theta = Sobel.invoke(self.input, 3, False)

        out_xdim = self.output.getXDim()
        out_ydim = self.output.getYDim()
        diag = self.input.getDiagonal()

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
            cos_phi = det_cos_arr(phi)
            sin_phi = det_sin_arr(phi)

            sub = full[:, :, c]
            # The centre may lie on either side of the edge: vote both ways.
            for r in range(1, diag):
                for sign in (1, -1):
                    a = round_half_up_arr(xs - sign * r * cos_phi)
                    b = round_half_up_arr(ys - sign * r * sin_phi)
                    valid = (a >= 0) & (a < out_xdim) & (b >= 0) & (b < out_ydim)
                    np.add.at(sub, (b[valid], a[valid]), 1)

        full = np.minimum(full, 255)
        self.output.setByteArray(full.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return HoughTransformCircle().preprocess(image)
