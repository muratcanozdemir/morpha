"""Suppress minima shallower than ``h`` grey levels."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....DoubleImage import DoubleImage

from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .FastGrayReconstruction import CONNECTIVITY8, FastGrayReconstruction

_BYTE_TO_DOUBLE = DoubleImage.byteToDouble


class GHMinima(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.h: int = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, h"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.h <= 0 or self.h >= 255:
            raise GlobalException("h must be greater than 0 and less than 255")

        # Byte and integer images saturate; a DoubleImage has no upper limit to clip to.
        fPlusH = self.input.newInstance(False)
        fPlusH.setDoubleArray(self.input.getDoubleArray() + self.h * _BYTE_TO_DOUBLE)

        self.output = FastGrayReconstruction.invoke(fPlusH, self.input, CONNECTIVITY8, True)

    @staticmethod
    def invoke(image: AnyImage, h: int) -> AnyImage:
        return GHMinima().preprocess(image, h)
