"""Per-channel 256-bin histogram, returned channel after channel."""

from __future__ import annotations

import numpy as np

from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...Image import Image


class Histogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.inputImage: Image | None = None
        self.normalized: bool | None = None
        self.inputFields = "inputImage,normalized"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.inputImage)
        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.inputImage.getCDim()

        pixels = self.inputImage.getByteArray().reshape(ydim, xdim, cdim)
        counts = np.empty((cdim, 256), dtype=np.float64)
        for c in range(cdim):
            counts[c] = np.bincount(pixels[:, :, c].ravel(), minlength=256)

        if self.normalized:
            counts /= xdim * ydim

        self.output = counts.reshape(-1).tolist()

    @staticmethod
    def invoke(image: Image, normalized: bool) -> list[float]:
        return Histogram().preprocess(image, normalized)
