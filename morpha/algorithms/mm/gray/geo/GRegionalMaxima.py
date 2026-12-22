"""One grey level (1/255) on the regional maxima, the plateaus with no higher neighbour, and 0
elsewhere.
"""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....DoubleImage import DoubleImage
from .....Image import Image
from .FastGrayReconstruction import CONNECTIVITY8, FastGrayReconstruction

_BYTE_TO_DOUBLE = DoubleImage.byteToDouble


def regionalMaxima(image: Image, values: np.ndarray) -> Image:
    """An image like ``image`` with 1/255 where ``values`` (its doubles, or their negation)
    belong to a regional maximum, and 0 elsewhere.

    A reconstruction from the next double below each value regains every pixel that has a
    path to a higher one, however small the difference.
    """
    shape = (image.getXDim(), image.getYDim(), image.getCDim())
    mask = DoubleImage(*shape)
    mask.setDoubleArray(values)
    marker = DoubleImage(*shape)
    marker.setDoubleArray(np.nextafter(values, -np.inf))
    rebuilt = FastGrayReconstruction.invoke(marker, mask, CONNECTIVITY8, False)

    output = image.newInstance(False)
    output.setDoubleArray(np.where(values > rebuilt.getDoubleArray(), _BYTE_TO_DOUBLE, 0.0))
    return output


class GRegionalMaxima(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = regionalMaxima(self.inputImage, self.inputImage.getDoubleArray())

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return GRegionalMaxima().preprocess(image)
