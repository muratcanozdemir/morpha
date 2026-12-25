"""Joint RGB histogram with 4 levels per channel."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class RGB64Histogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.inputImage: Image = UNSET
        self.normalized: bool = UNSET
        self.inputFields = "inputImage,normalized"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.inputImage)
        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.inputImage.getCDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")

        pixels = self.inputImage.getByteArray().reshape(ydim, xdim, cdim)
        r = pixels[:, :, 0] // 64
        g = pixels[:, :, 1] // 64
        b = pixels[:, :, 2] // 64
        bins = (r * 16 + g * 4 + b).ravel()

        counts = np.bincount(bins, minlength=64).astype(np.float64)

        if self.normalized:
            counts /= xdim * ydim

        self.output = counts.tolist()

    @staticmethod
    def invoke(image: Image | np.ndarray, normalized: bool = False) -> list[float]:
        return RGB64Histogram().preprocess(image, normalized)
