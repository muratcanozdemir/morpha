"""Histogram, over contour pixels, of the foreground fraction on a circle around each."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv, round_half_up, trunc_int32
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ..geometric.KeepLargestCC import KeepLargestCC
from ..mm.binary.BInternGradient import BInternGradient
from ..mm.binary.geo.BFillHole import BFillHole


class EdgeBackForeRatioHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.bins: int = UNSET
        self.windowRadius: int = UNSET
        self.inputFields = "input, bins, windowRadius"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        requireAtLeast("bins", self.bins, 1)
        requireAtLeast("windowRadius", self.windowRadius, 1)
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()

        self.input = KeepLargestCC.invoke(self.input)
        self.input = BFillHole.invoke(self.input)

        borderImage = BInternGradient.invoke(self.input, FlatSE.square(3), False)

        self.output = [0.0] * self.bins

        mask = FlatSE.circle(self.windowRadius)
        coords = mask.getCoords()

        size = 0
        for x in range(xdim):
            for y in range(ydim):
                if borderImage.getXYBoolean(x, y):
                    foreground = 0.0
                    for i in range(len(coords)):
                        _x = x - coords[i].x
                        _y = y - coords[i].y
                        if _x >= 0 and _y >= 0 and _x < xdim and _y < ydim:
                            if self.input.getXYBoolean(_x, _y):
                                foreground += 1.0

                    ratio = fdiv(foreground, len(coords))
                    size += 1
                    self.output[trunc_int32(round_half_up(ratio * (self.bins - 1)))] += 1.0

        for i in range(len(self.output)):
            self.output[i] = fdiv(self.output[i], size)

    @staticmethod
    def invoke(img: Image | np.ndarray, bins: int, windowRadius: int) -> list[float]:
        requireForeground(img)
        return EdgeBackForeRatioHistogram().preprocess(img, bins, windowRadius)
