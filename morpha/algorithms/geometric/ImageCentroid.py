"""Intensity-weighted centroid of a mono-channel image."""

from __future__ import annotations

import numpy as np

from ..._numerics import Point, trunc_int32
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools


class ImageCentroid(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Point | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()

        if cdim != 1:
            raise GlobalException("Only single-channel images are supported")

        img = self.input.getDoubleArray().reshape(ydim, xdim).T  # [x][y]
        xIdx = np.arange(xdim, dtype=np.float64)[:, None]
        yIdx = np.arange(ydim, dtype=np.float64)[None, :]

        xp = (xIdx * img).reshape(-1)
        yp = (yIdx * img).reshape(-1)

        x_c = float(np.cumsum(xp)[-1]) if xp.size else 0.0
        y_c = float(np.cumsum(yp)[-1]) if yp.size else 0.0

        volume = Tools.volume(self.input, 0)
        if volume == 0:
            raise GlobalException("Empty shape: the image has no foreground")

        self.output = Point(trunc_int32(x_c / volume), trunc_int32(y_c / volume))

    @staticmethod
    def invoke(image: Image) -> Point:
        return ImageCentroid().preprocess(image)
