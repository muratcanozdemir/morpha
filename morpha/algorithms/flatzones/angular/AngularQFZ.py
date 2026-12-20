"""(alpha, omega)-connected components (Soille, 2008) of a hue image in [0, 1], with the circular distance. ``omega`` bounds the
largest distance between any two pixels of a component.
"""

from __future__ import annotations

from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage
from .._constrained import hue_zones


class AngularQFZ(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image | None = None
        self.alpha: float | None = None
        self.omega: float | None = None
        self.output: Image | None = None
        self.inputFields = "input,alpha,omega"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        if not (0.0 <= self.alpha <= 1.0 and 0.0 <= self.omega <= 1.0):
            raise GlobalException("Arguments out of range.")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        hues = self.input.getDoubleArray().reshape(ydim, xdim)
        labels, _ = hue_zones(hues, self.alpha, self.omega, self.connectivity)
        self.output = IntegerImage(xdim, ydim, 1)
        self.output.setIntArray(labels.ravel())

    @staticmethod
    def invoke(img: Image, alpha: float, omega: float, connectivity: int = 8) -> Image:
        algorithm = AngularQFZ()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)
