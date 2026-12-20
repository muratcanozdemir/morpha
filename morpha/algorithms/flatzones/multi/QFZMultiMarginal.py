"""(alpha, omega)-connected components (Soille, 2008) of a multichannel image; both limits apply to every
channel.
"""

from __future__ import annotations

from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage
from .._constrained import marginal_zones


class QFZMultiMarginal(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image | None = None
        self.alpha: int | None = None
        self.omega: int | None = None
        self.output: Image | None = None
        self.inputFields = "input,alpha,omega"
        self.outputFields = "output"

    def execute(self) -> None:
        if not (0 <= self.alpha <= 254 and 0 <= self.omega <= 254):
            raise GlobalException("Arguments out of range.")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        values = self.input.getByteArray().reshape(ydim, xdim, self.input.getCDim()).astype("int64")
        labels, _ = marginal_zones(values, self.alpha, self.omega, self.connectivity)
        self.output = IntegerImage(xdim, ydim, 1)
        self.output.setIntArray(labels.ravel())

    @staticmethod
    def invoke(img: Image, alpha: int, omega: int, connectivity: int = 8) -> Image:
        algorithm = QFZMultiMarginal()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)
