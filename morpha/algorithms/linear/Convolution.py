"""Convolution with a non-flat kernel, mirroring at the borders. Kernels with a non-zero sum are
normalised by it.
"""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...Image import Image
from ...util.se import NonFlatSE
from ...util.Tools import Tools


def _mirror(a: np.ndarray, size: int) -> np.ndarray:
    """Reflect indices about the first and last pixel (``dcb|abcd|cba``)."""
    if size == 1:
        return np.zeros_like(a)
    a = np.mod(a, 2 * size - 2)
    return np.where(a < size, a, 2 * size - 2 - a)


class Convolution(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: NonFlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        self.output = DoubleImage(self.input, False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        self.cdim = self.output.getCDim()

        coords = self.se.getCoords()

        coeffSum = 0.0
        kernelValues = []
        for p in coords:
            kernel = self.se.getXYDouble(p.x + self.se.center.x, p.y + self.se.center.y)
            coeffSum += kernel
            kernelValues.append(kernel)

        # X[y, x] == x, Y[y, x] == y: pixel-position grids matching the
        # (ydim, xdim, cdim) layout used throughout.
        X, Y = np.meshgrid(np.arange(self.xdim), np.arange(self.ydim))
        img = self.input.getDoubleArray().reshape(self.ydim, self.xdim, self.cdim)

        output = np.zeros((self.ydim, self.xdim, self.cdim), dtype=np.float64)
        for p, kernel in zip(coords, kernelValues):
            _x = _mirror(X - p.x, self.xdim)
            _y = _mirror(Y - p.y, self.ydim)
            output += img[_y, _x, :] * kernel

        if Tools.cmpr(coeffSum, 0.0) != 0:
            output = output / coeffSum

        self.output.setDoubleArray(output.reshape(-1))

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(image: AnyImage, se: NonFlatSE) -> AnyImage:
        return Convolution().preprocess(image, se)
