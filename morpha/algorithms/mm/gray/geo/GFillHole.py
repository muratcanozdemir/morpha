"""Fill the regional minima not connected to the image border."""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .FastGrayReconstruction import CONNECTIVITY4, FastGrayReconstruction


class GFillHole(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        image = self.inputImage
        shape = (image.getYDim(), image.getXDim(), image.getCDim())
        values = image.getDoubleArray().reshape(shape)
        seeds = np.full_like(values, values.max())
        for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
            seeds[edge] = values[edge]
        marker = image.newInstance(False)
        marker.setDoubleArray(seeds.reshape(-1))
        # 4-connected background, so that 8-connected contours enclose their interior.
        self.output = FastGrayReconstruction.invoke(marker, image, CONNECTIVITY4, True)

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return GFillHole().preprocess(image)
