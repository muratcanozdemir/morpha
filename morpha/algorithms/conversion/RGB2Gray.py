"""ITU-R BT.601 luma."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated


class RGB2Gray(Algorithm):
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
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        self.output.setDoubleArray(gray.reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(r: float, g: float, b: float) -> float:
        """The grey level of one RGB pixel.

        Deprecated: use ``invoke`` on a 1 x 1 image.

        NumPy: ``np.dot([r, g, b], [0.299, 0.587, 0.114])``
        """
        return 0.299 * r + 0.587 * g + 0.114 * b

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2Gray().preprocess(image)
