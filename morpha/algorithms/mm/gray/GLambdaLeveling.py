"""Lambda-leveling of a marker towards the input."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ...._validate import requireNoNaN, requireSameDimensions
from ....Algorithm import Algorithm
from ....DoubleImage import DoubleImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from ._flat import shifted_extremum

_BYTE_TO_DOUBLE = DoubleImage.byteToDouble


class GLambdaLeveling(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.lambda_: int = UNSET
        self.marker: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,marker,se,lambda_"
        self.outputFields = "output"
        self.cdim = 0
        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        self.cdim = self.input.getCDim()
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        if self.lambda_ < 0 or self.lambda_ > 254:
            raise GlobalException("lambda_ must be from 0 to 254")

        requireSameDimensions(self.input, self.marker)
        requireNoNaN(self.input, self.marker)
        shape = (self.ydim, self.xdim, self.cdim)
        image = self.input.getDoubleArray().reshape(shape)
        level = self.marker.getDoubleArray().reshape(shape)
        # ``lambda_`` counts grey levels of 1/255. The margin absorbs the rounding of the
        # differences, and is below one step of an IntegerImage.
        margin = self.lambda_ * _BYTE_TO_DOUBLE + 1.0e-12
        dilation = [(p.x, p.y, 0.0) for p in self.se.getCoords()]
        erosion = [(p.x, p.y, 0.0) for p in self.se.reflection().getCoords()]
        while True:
            # Each pixel counts among its own neighbours, so that a step never moves away
            # from the input, whatever the element.
            localMax = np.fmax(level, shifted_extremum(level, dilation, np.fmax))
            localMin = np.fmin(level, shifted_extremum(level, erosion, np.fmin))
            following = np.where(image - level > margin, np.minimum(image, localMax), level)
            following = np.where(level - image > margin, np.maximum(image, localMin), following)
            if np.array_equal(following, level):
                break
            level = following

        # As the pixelwise minimum and maximum do: double if either argument is.
        if isinstance(self.input, DoubleImage):
            self.output = DoubleImage(self.marker, False)
        else:
            self.output = self.marker.newInstance(False)
        self.output.setDoubleArray(level.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, marker: AnyImage, se: FlatSE, lambda_: int) -> AnyImage:
        return GLambdaLeveling().preprocess(image, marker, se, lambda_)
