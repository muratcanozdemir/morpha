"""For each pixel, the largest ``alpha' <= alpha`` that yields its (alpha, omega)-connected
component.
"""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ...._validate import requireByteRange
from ....Algorithm import Algorithm
from ....ByteImage import ByteImage
from ....GlobalException import GlobalException
from ....Image import Image
from .._constrained import marginal_zones


class GrayQFZLocalRanges(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image = UNSET
        self.alpha: int = UNSET
        self.omega: int = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,alpha,omega"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        if not (0 <= self.alpha <= 255 and 0 <= self.omega <= 255):
            raise GlobalException("Arguments out of range.")
        requireByteRange(self.input)
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        values = self.input.getByteArray().reshape(ydim, xdim, self.input.getCDim()).astype("int64")
        _, levels = marginal_zones(values, self.alpha, self.omega, self.connectivity)
        self.output = ByteImage(self.input, False)
        self.output.setByteArray(levels.ravel())

    @staticmethod
    def invoke(img: AnyImage, alpha: int, omega: int, connectivity: int = 8) -> AnyImage:
        algorithm = GrayQFZLocalRanges()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)
