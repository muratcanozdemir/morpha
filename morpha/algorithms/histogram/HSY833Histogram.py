"""Joint histogram of a quantised HSY image with 8x3x3 bins."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireByteRange, requireQuantisedHSY
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class HSY833Histogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.inputImage: Image = UNSET
        self.normalized: bool = UNSET
        self.inputFields = "inputImage,normalized"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.inputImage.getCDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")

        requireByteRange(self.inputImage)
        pixels = self.inputImage.getByteArray().reshape(ydim, xdim, cdim)
        requireQuantisedHSY(pixels, (8, 3, 3), "NonUniformHSY833")
        hue = pixels[:, :, 0]
        sat = pixels[:, :, 1]
        lum = pixels[:, :, 2]
        bins = (hue * 9 + sat * 3 + lum).ravel()

        counts = np.bincount(bins, minlength=72).astype(np.float64)

        if self.normalized:
            counts /= xdim * ydim

        self.output = counts.tolist()

    @staticmethod
    def invoke(image: Image | np.ndarray, normalized: bool = False) -> list[float]:
        return HSY833Histogram().preprocess(image, normalized)
