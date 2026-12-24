"""Mean of the three channels."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated


class RGB2AVG(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input.getXDim(), self.input.getYDim(), 1)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus RGB image")

        rgb = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        avg = (rgb[:, :, 0] + rgb[:, :, 1] + rgb[:, :, 2]) / 3.0
        self.output.setDoubleArray(avg.reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(r: int, g: int, b: int) -> float:
        """The mean of the three values of one pixel.

        Deprecated: use ``invoke`` on a 1 x 1 image.

        NumPy: ``np.mean([r, g, b])``
        """
        return (r + g + b) / 3.0

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2AVG().preprocess(image)
