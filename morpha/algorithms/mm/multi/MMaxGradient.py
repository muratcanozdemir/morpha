"""Maximum over channels of the morphological gradient."""

from __future__ import annotations


from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from ..gray.GGradient import GGradient


class MMaxGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        gradient = GGradient.invoke(self.input, self.se)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()

        self.output = self.input.newInstance(xdim, ydim, 1)
        values = gradient.getDoubleArray().reshape(ydim, xdim, cdim)
        self.output.setDoubleArray(values.max(axis=-1).reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return MMaxGradient().preprocess(image, se)
