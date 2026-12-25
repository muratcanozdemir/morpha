"""Joint histogram of a quantised HSY image with 7x4x4 bins."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireByteRange, requireQuantisedHSY
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class HSY744Histogram(Algorithm):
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
        requireQuantisedHSY(pixels, (7, 4, 4), "NonUniformHSY744")
        hue = pixels[:, :, 0]
        sat = pixels[:, :, 1]
        lum = pixels[:, :, 2]
        bins = (hue * 16 + sat * 4 + lum).ravel()

        counts = np.bincount(bins, minlength=112).astype(np.float64)

        if self.normalized:
            counts /= xdim * ydim

        self.output = counts.tolist()

    @staticmethod
    def invoke(image: Image | np.ndarray, normalized: bool = False) -> list[float]:
        return HSY744Histogram().preprocess(image, normalized)
