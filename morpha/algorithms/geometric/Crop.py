"""Extract the rectangle between two corners; the far edge is excluded."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class Crop(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.p1: Point = UNSET
        self.p2: Point = UNSET
        self.inputFields = "input,p1,p2"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()

        if (
            self.p1.x < 0
            or self.p2.x < 0
            or self.p1.x > xdim
            or self.p2.x > xdim
            or self.p1.y < 0
            or self.p2.y < 0
            or self.p1.y > ydim
            or self.p2.y > ydim
        ):
            raise GlobalException("Error: coordinates outside of image")

        upLeftX = min(self.p1.x, self.p2.x)
        upLeftY = min(self.p1.y, self.p2.y)

        downRightX = max(self.p1.x, self.p2.x)
        downRightY = max(self.p1.y, self.p2.y)

        if upLeftX == downRightX or upLeftY == downRightY:
            raise GlobalException("Error: the rectangle is empty")

        self.output = self.input.newInstance(downRightX - upLeftX, downRightY - upLeftY, cdim)

        src = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        cropped = src[upLeftY:downRightY, upLeftX:downRightX, :]
        self.output.setDoubleArray(cropped.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, p1: Point, p2: Point) -> AnyImage:
        return Crop().preprocess(image, p1, p2)
