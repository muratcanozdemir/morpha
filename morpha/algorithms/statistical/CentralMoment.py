"""Central moment of each channel, taken about its intensity centroid."""

from __future__ import annotations

import numpy as np

from ..._validate import requireAtLeast
from ..._typing import UNSET
from ..._numerics import det_pow_arr
from ...Algorithm import Algorithm
from ...Image import Image


class CentralMoment(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.momentX: int = UNSET
        self.momentY: int = UNSET
        self.inputFields = "input, momentX, momentY"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("momentX", self.momentX, 0)
        requireAtLeast("momentY", self.momentY, 0)
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        pixels = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        x = np.arange(xdim, dtype=np.float64)
        y = np.arange(ydim, dtype=np.float64)
        self.output = []
        for c in range(cdim):
            f = pixels[:, :, c]
            mass = float(f.sum())
            if mass == 0.0:
                self.output.append(0.0)
                continue
            dx = x - float((f.sum(axis=0) * x).sum()) / mass
            dy = y - float((f.sum(axis=1) * y).sum()) / mass
            weight = det_pow_arr(dy, self.momentY)[:, None] * det_pow_arr(dx, self.momentX)[None, :]
            self.output.append(float((weight * f).sum()))

    @staticmethod
    def invoke(input: Image | np.ndarray, momentX: int, momentY: int) -> list[float]:
        return CentralMoment().preprocess(input, momentX, momentY)
