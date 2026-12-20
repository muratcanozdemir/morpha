"""Maximum over channels of the morphological gradient."""

from __future__ import annotations

import numpy as np

from ....Algorithm import Algorithm
from ....ByteImage import ByteImage
from ....Image import Image
from ....util.se import FlatSE
from ..gray.GGradient import GGradient


class MMaxGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        gradient = GGradient.invoke(self.input, self.se)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()

        self.output = ByteImage(xdim, ydim, 1)
        gradientArr = gradient.getByteArray().reshape(ydim, xdim, cdim)
        outArr = np.max(gradientArr, axis=-1)
        self.output.setByteArray(outArr.reshape(-1))

    @staticmethod
    def invoke(image: Image, se: FlatSE) -> Image:
        return MMaxGradient().preprocess(image, se)
