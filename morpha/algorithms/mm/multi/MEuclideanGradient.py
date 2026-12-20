"""Norm of the per-channel internal gradients, divided by ``sqrt(cdim)``."""

from __future__ import annotations

import math

import numpy as np

from ....Algorithm import Algorithm
from ....DoubleImage import DoubleImage
from ....Image import Image
from ....util.se import FlatSE
from ..gray.GInternGradient import GInternGradient


class MEuclideanGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        gradient = GInternGradient.invoke(self.input, self.se)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()

        self.output = DoubleImage(xdim, ydim, 1)

        normalizer = math.sqrt(cdim)
        gradientArr = gradient.getDoubleArray().reshape(ydim, xdim, cdim)
        sumSquares = np.cumsum(gradientArr * gradientArr, axis=-1)[..., -1]
        norm = np.sqrt(sumSquares)
        self.output.setDoubleArray((norm / normalizer).reshape(-1))

    @staticmethod
    def invoke(image: Image, se: FlatSE) -> Image:
        return MEuclideanGradient().preprocess(image, se)
