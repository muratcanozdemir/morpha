"""Per-channel histogram equalisation."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...Image import Image
from .Histogram import Histogram


class Equalization(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.inputImage: Image | None = None
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.inputImage.newInstance(True)

        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.output.getCDim()

        histo = Histogram.invoke(self.inputImage, True)
        pixels = self.inputImage.getByteArray().reshape(ydim, xdim, cdim)
        out = np.empty((ydim, xdim, cdim), dtype=np.float64)
        for c in range(cdim):
            table = np.cumsum(np.asarray(histo[c * 256 : c * 256 + 256], dtype=np.float64))
            out[:, :, c] = table[pixels[:, :, c]]

        self.output.setDoubleArray(out.reshape(-1))

    @staticmethod
    def invoke(image: Image) -> Image:
        return Equalization().preprocess(image)
