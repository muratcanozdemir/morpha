"""Intensity-weighted centroid of a mono-channel image, as a ``Point2D``: it usually falls
between pixels.
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._numerics import Point2D
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools


class ImageCentroid(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Point2D = UNSET
        self.input: Image = UNSET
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

        self.output = Point2D(x_c / volume, y_c / volume)

    @staticmethod
    def invoke(image: Image | np.ndarray) -> Point2D:
        return ImageCentroid().preprocess(image)
