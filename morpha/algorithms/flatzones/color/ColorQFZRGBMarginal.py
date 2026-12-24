"""(alpha, omega)-connected components (Soille, 2008) of an RGB image; both limits apply to every
channel.

References:

- Soille (2008), https://doi.org/10.1109/TPAMI.2007.70817
"""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ...._validate import requireByteRange
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage
from .._constrained import marginal_zones


class ColorQFZRGBMarginal(Algorithm):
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
        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")
        if not (0 <= self.alpha <= 255 and 0 <= self.omega <= 255):
            raise GlobalException("Arguments out of range.")
        requireByteRange(self.input)
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        values = self.input.getByteArray().reshape(ydim, xdim, self.input.getCDim()).astype("int64")
        labels, _ = marginal_zones(values, self.alpha, self.omega, self.connectivity)
        self.output = IntegerImage(xdim, ydim, 1)
        self.output.setIntArray(labels.ravel())

    @staticmethod
    def invoke(img: AnyImage, alpha: int, omega: int, connectivity: int = 8) -> AnyImage:
        algorithm = ColorQFZRGBMarginal()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)
