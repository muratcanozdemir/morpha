"""Farthest over nearest contour distance from the centroid."""

from __future__ import annotations

import math

import numpy as np
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ..geometric.ImageCentroid import ImageCentroid
from ..geometric.KeepLargestCC import KeepLargestCC
from ..mm.binary.BInternGradient import BInternGradient
from ..mm.binary.geo.BFillHole import BFillHole


class Dispersion(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        self.input = KeepLargestCC.invoke(self.input)
        self.input = BFillHole.invoke(self.input)

        centroid = ImageCentroid.invoke(self.input)

        borderImage = BInternGradient.invoke(self.input, FlatSE.square(3), False)

        maximum = 0.0
        minimum = math.inf
        for x in range(xdim):
            for y in range(ydim):
                if borderImage.getXYBoolean(x, y):
                    tmp = math.sqrt(
                        (x - centroid.x) * (x - centroid.x) + (y - centroid.y) * (y - centroid.y)
                    )
                    if tmp > maximum:
                        maximum = tmp
                    if tmp < minimum:
                        minimum = tmp

        if minimum != 0.0:
            self.output = maximum / minimum
        else:
            self.output = 0.0

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        return Dispersion().preprocess(img)
