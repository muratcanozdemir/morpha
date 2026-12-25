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


def _pad(img: np.ndarray, rows: tuple[int, int], columns: tuple[int, int]) -> np.ndarray:
    """``(ydim, xdim, cdim)`` with that many mirrored rows and columns around it."""
    ydim, xdim = img.shape[:2]
    y = _mirror(np.arange(-rows[0], ydim + rows[1]), ydim)
    x = _mirror(np.arange(-columns[0], xdim + columns[1]), xdim)
    return img.take(y, axis=0).take(x, axis=1)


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

        img = self.input.getDoubleArray().reshape(self.ydim, self.xdim, self.cdim)

        # The image, mirrored out as far as the element reaches, so that the
        # samples at each offset are one slice of it.
        left = max([0] + [p.x for p in coords])
        right = max([0] + [-p.x for p in coords])
        top = max([0] + [p.y for p in coords])
        bottom = max([0] + [-p.y for p in coords])
        padded = _pad(img, (top, bottom), (left, right))

        output = np.zeros((self.ydim, self.xdim, self.cdim), dtype=np.float64)
        for p, kernel in zip(coords, kernelValues):
            x, y = left - p.x, top - p.y
            output += padded[y : y + self.ydim, x : x + self.xdim] * kernel

        if Tools.cmpr(coeffSum, 0.0) != 0:
            output = output / coeffSum

        self.output.setDoubleArray(output.reshape(-1))

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(image: AnyImage, se: NonFlatSE) -> AnyImage:
        return Convolution().preprocess(image, se)
