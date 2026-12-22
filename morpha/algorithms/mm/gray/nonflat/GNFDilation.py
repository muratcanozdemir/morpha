"""Non-flat dilation."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se.NonFlatSE import NonFlatSE
from .._flat import nonflat_dilation


class GNFDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: NonFlatSE = UNSET
        self.inputFields = "input, se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        image = self.input.getDoubleArray().reshape(
            self.input.getYDim(), self.input.getXDim(), self.input.getCDim()
        )
        result = nonflat_dilation(image, self.se)
        self.output.setDoubleArray(result.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, se: NonFlatSE) -> AnyImage:
        return GNFDilation().preprocess(image, se)
