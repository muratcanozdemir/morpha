"""Like ``CircularWidthFactor2``, with rings reaching the farthest contour point."""

from __future__ import annotations

import math

import numpy as np

from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..geometric.ImageCentroid import ImageCentroid
from ._util import boundary


class CircularWidthFactor3(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.slides: int | None = None
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        centroid = ImageCentroid.invoke(self.input)
        radius = max(
            (
                math.sqrt((x - centroid.x) * (x - centroid.x) + (y - centroid.y) * (y - centroid.y))
                for x, y in boundary(self.input)
            ),
            default=0.0,
        )
        pixels = self.input.getDoubleArray().reshape(ydim, xdim)
        Y, X = np.mgrid[0:ydim, 0:xdim]
        distance = np.sqrt(
            (X - centroid.x) * (X - centroid.x) + (Y - centroid.y) * (Y - centroid.y)
        )
        rings = [
            fdiv(
                float(pixels[distance <= radius * (i + 1) / self.slides + 1e-9].sum()),
                float(pixels.sum()),
            )
            for i in range(self.slides)
        ]
        self.output = np.diff(rings, prepend=0.0).tolist()

    @staticmethod
    def invoke(img: Image, slides: int) -> list[float]:
        return CircularWidthFactor3().preprocess(img, slides)
