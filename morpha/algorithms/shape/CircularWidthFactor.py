"""Fraction of the shape inside each of ``slides`` growing discs about the centroid."""

from __future__ import annotations

import numpy as np

from ..._validate import requireAtLeast
from ..._typing import UNSET
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..geometric.ImageCentroid import ImageCentroid


class CircularWidthFactor(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.slides: int = UNSET
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("slides", self.slides, 1)
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        centroid = ImageCentroid.invoke(self.input)
        radius = min(centroid.x, xdim - 1 - centroid.x, centroid.y, ydim - 1 - centroid.y)
        pixels = self.input.getDoubleArray().reshape(ydim, xdim)
        Y, X = np.mgrid[0:ydim, 0:xdim]
        distance = np.sqrt(
            (X - centroid.x) * (X - centroid.x) + (Y - centroid.y) * (Y - centroid.y)
        )
        rings = np.zeros(self.slides)  # up front: too many slides fail here, not in the loop
        for i in range(self.slides):
            rings[i] = fdiv(
                float(pixels[distance <= radius * (i + 1) / self.slides + 1e-9].sum()),
                float(pixels.sum()),
            )
        self.output = rings.tolist()

    @staticmethod
    def invoke(img: Image | np.ndarray, slides: int) -> list[float]:
        return CircularWidthFactor().preprocess(img, slides)
