"""Sobel gradient: x, y, magnitude or direction."""

from __future__ import annotations

import math

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point, det_atan2
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import NonFlatSE
from ..histogram.ContrastStretch import ContrastStretch
from .Convolution import Convolution

_GX_KERNEL = [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]
_GY_KERNEL = [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]


class Sobel(Algorithm):
    GX = 0
    GY = 1
    GRAD = 2
    THETA = 3

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.type: int = UNSET
        self.normalized: bool = UNSET
        self.inputFields = "input,type,normalized"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.type == Sobel.GX:
            kernel = NonFlatSE(Point(1, 1), _GX_KERNEL)
            self.output = Convolution.invoke(self.input, kernel)
            if self.normalized:
                self.output = ContrastStretch.invoke(self.output)

        elif self.type == Sobel.GY:
            kernel = NonFlatSE(Point(1, 1), _GY_KERNEL)
            self.output = Convolution.invoke(self.input, kernel)
            if self.normalized:
                self.output = ContrastStretch.invoke(self.output)

        elif self.type == Sobel.GRAD:
            gradx = Convolution.invoke(self.input, NonFlatSE(Point(1, 1), _GX_KERNEL))
            grady = Convolution.invoke(self.input, NonFlatSE(Point(1, 1), _GY_KERNEL))

            self.output = DoubleImage(self.input, False)
            for i in range(gradx.getSize()):
                px = gradx.getDouble(i)
                py = grady.getDouble(i)
                self.output.setDouble(i, math.sqrt(px * px + py * py))
            if self.normalized:
                self.output = ContrastStretch.invoke(self.output)

        elif self.type == Sobel.THETA:
            gradx = Convolution.invoke(self.input, NonFlatSE(Point(1, 1), _GX_KERNEL))
            grady = Convolution.invoke(self.input, NonFlatSE(Point(1, 1), _GY_KERNEL))

            self.output = DoubleImage(self.input, False)
            for i in range(self.output.getSize()):
                px = gradx.getDouble(i)
                py = grady.getDouble(i)
                self.output.setDouble(i, det_atan2(py, px))
            if self.normalized:
                self.output = ContrastStretch.invoke(self.output)

        else:
            raise GlobalException("Unsupported operation type")

    @staticmethod
    def invoke(image: AnyImage, type: int = GRAD, normalized: bool = False) -> AnyImage:
        return Sobel().preprocess(image, type, normalized)
