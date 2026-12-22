"""Per-channel histogram equalisation."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import grayLevels
from ...Algorithm import Algorithm
from ...Image import Image
from .Histogram import Histogram


class Equalization(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.output: Image = UNSET
        self.inputImage: Image = UNSET
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.inputImage.newInstance(True)

        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.output.getCDim()

        histo = Histogram.invoke(self.inputImage, True, self.levels)
        pixels = grayLevels(self.inputImage, self.levels).reshape(ydim, xdim, cdim)
        out = np.empty((ydim, xdim, cdim), dtype=np.float64)
        for c in range(cdim):
            table = np.cumsum(
                np.asarray(histo[c * self.levels : (c + 1) * self.levels], dtype=np.float64)
            )
            out[:, :, c] = table[pixels[:, :, c]]

        self.output.setDoubleArray(out.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, levels: int = 256) -> AnyImage:
        algorithm = Equalization()
        algorithm.levels = levels
        return algorithm.preprocess(image)
