"""Angle in degrees, image coordinates, of the best mirror axis through the centroid."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._numerics import det_cos, det_sin
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools


class AxisOfSymmetry(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        mask = self.input.getBooleanArray().reshape(ydim, xdim)
        ys, xs = np.nonzero(mask)
        if not xs.size:
            raise GlobalException("Empty shape")
        cx, cy = xs.mean(), ys.mean()
        best, best_score = 0.0, -1.0
        for degrees in range(180):
            c, s = (
                det_cos(Tools.degree2radian(2 * degrees)),
                det_sin(Tools.degree2radian(2 * degrees)),
            )
            # Reflect the foreground about the line through the centroid at this angle.
            rx = np.floor(cx + c * (xs - cx) + s * (ys - cy) + 0.5).astype(np.int64)
            ry = np.floor(cy + s * (xs - cx) - c * (ys - cy) + 0.5).astype(np.int64)
            inside = (rx >= 0) & (rx < xdim) & (ry >= 0) & (ry < ydim)
            score = np.count_nonzero(mask[ry[inside], rx[inside]]) / xs.size
            if score > best_score:
                best, best_score = float(degrees), score
        self.output = best

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        return AxisOfSymmetry().preprocess(img)
