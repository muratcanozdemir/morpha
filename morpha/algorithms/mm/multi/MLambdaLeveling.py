"""Lambda-leveling under a vector ordering."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ...._validate import requireNoNaN, requireSameDimensions
from ....Algorithm import Algorithm
from ....DoubleImage import DoubleImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.ordering import AlgebraicOrdering
from ....util.se import FlatSE
from ....util.Tools import Tools
from .._iterate import untilStable

_BYTE_TO_DOUBLE = DoubleImage.byteToDouble


class MLambdaLeveling(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.lambda_: int = UNSET
        self.marker: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.or_: AlgebraicOrdering = UNSET
        self.inputFields = "input,marker,se,or_,lambda_"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        requireNoNaN(self.input, self.marker)
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if self.lambda_ < 0 or self.lambda_ > 254:
            raise GlobalException("lambda_ must be from 0 to 254")

        requireSameDimensions(self.input, self.marker)
        # Double if either argument is, so that no input value is quantised.
        if isinstance(self.input, DoubleImage):
            self.marker = DoubleImage(self.marker, True)
        self.output = untilStable(self.marker, lambda marker: self._level(marker, self.input))

    def _level(self, marker: Image, input: Image) -> Image:
        tmp = marker.newInstance(True)
        for x in range(self.xdim):
            for y in range(self.ydim):
                m = marker.getVXYDouble(x, y)
                i = input.getVXYDouble(x, y)
                if self.or_.compare(i, Tools.VAddC(m, self.lambda_ * _BYTE_TO_DOUBLE)) > 0:
                    tmp.setVXYDouble(
                        x, y, self.or_.min(i, self._getMax(marker, x, y, self.se.getCoords()))
                    )
                elif self.or_.compare(m, Tools.VAddC(i, self.lambda_ * _BYTE_TO_DOUBLE)) > 0:
                    tmp.setVXYDouble(
                        x, y, self.or_.max(i, self._getMin(marker, x, y, self.se.getCoords()))
                    )
        return tmp

    def _getMin(self, img: Image, x: int, y: int, coords):
        # The pixel counts among its own neighbours, so that a step never moves away from
        # the input, whatever the element.
        samples = [img.getVXYDouble(x, y)] + [
            img.getVXYDouble(x + p.x, y + p.y)
            for p in coords
            if 0 <= x + p.x < self.xdim and 0 <= y + p.y < self.ydim
        ]
        return self.or_.min(samples)

    def _getMax(self, img: Image, x: int, y: int, coords):
        # The pixel counts among its own neighbours, so that a step never moves away from
        # the input, whatever the element.
        samples = [img.getVXYDouble(x, y)] + [
            img.getVXYDouble(x - p.x, y - p.y)
            for p in coords
            if 0 <= x - p.x < self.xdim and 0 <= y - p.y < self.ydim
        ]
        return self.or_.max(samples)

    @staticmethod
    def invoke(
        image: AnyImage, marker: AnyImage, se: FlatSE, or_: AlgebraicOrdering, lambda_: int
    ) -> AnyImage:
        return MLambdaLeveling().preprocess(image, marker, se, or_, lambda_)
