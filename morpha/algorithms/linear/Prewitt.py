"""Prewitt gradient: x, y, magnitude or direction."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point, det_atan2_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import NonFlatSE
from ..histogram.ContrastStretch import ContrastStretch
from .Convolution import Convolution

_GX_KERNEL = [[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]]
_GY_KERNEL = [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]]


def _magnitude(gradx: Image, grady: Image) -> np.ndarray:
    x, y = gradx.getDoubleArray(), grady.getDoubleArray()
    with np.errstate(over="ignore"):  # as for Python floats, which give inf
        return np.sqrt(x * x + y * y)


class Prewitt(Algorithm):
    GX = 0
    GY = 1
    GRAD = 2
    THETA = 3

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.inputImage: Image = UNSET
        self.type: int = UNSET
        self.inputFields = "inputImage,type"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.type == Prewitt.GX:
            kernel = NonFlatSE(Point(1, 1), _GX_KERNEL)
            self.output = Convolution.invoke(self.inputImage, kernel)
            self.output = ContrastStretch.invoke(self.output)

        elif self.type == Prewitt.GY:
            kernel = NonFlatSE(Point(1, 1), _GY_KERNEL)
            self.output = Convolution.invoke(self.inputImage, kernel)
            self.output = ContrastStretch.invoke(self.output)

        elif self.type == Prewitt.GRAD:
            gradx = Convolution.invoke(self.inputImage, NonFlatSE(Point(1, 1), _GX_KERNEL))
            grady = Convolution.invoke(self.inputImage, NonFlatSE(Point(1, 1), _GY_KERNEL))

            self.output = DoubleImage(self.inputImage, False)
            self.output.setDoubleArray(_magnitude(gradx, grady))
            self.output = ContrastStretch.invoke(self.output)

        elif self.type == Prewitt.THETA:
            gradx = Convolution.invoke(self.inputImage, NonFlatSE(Point(1, 1), _GX_KERNEL))
            grady = Convolution.invoke(self.inputImage, NonFlatSE(Point(1, 1), _GY_KERNEL))

            self.output = DoubleImage(self.inputImage, False)
            self.output.setDoubleArray(
                det_atan2_arr(grady.getDoubleArray(), gradx.getDoubleArray())
            )
            self.output = ContrastStretch.invoke(self.output)

        else:
            raise GlobalException("Unsupported operation type")

    @staticmethod
    def invoke(image: AnyImage, type: int = GRAD) -> AnyImage:
        return Prewitt().preprocess(image, type)
