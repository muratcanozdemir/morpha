"""Per-channel histogram, returned channel after channel: 256 bins by default, one per byte
value, or ``levels`` bins over [0, 1]."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import grayLevels
from ...Algorithm import Algorithm
from ...Image import Image


class Histogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.output: list[float] = UNSET
        self.inputImage: Image = UNSET
        self.normalized: bool = UNSET
        self.inputFields = "inputImage,normalized"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.inputImage.getCDim()

        pixels = grayLevels(self.inputImage, self.levels).reshape(ydim, xdim, cdim)
        counts = np.empty((cdim, self.levels), dtype=np.float64)
        for c in range(cdim):
            counts[c] = np.bincount(pixels[:, :, c].ravel(), minlength=self.levels)

        if self.normalized:
            counts /= xdim * ydim

        self.output = counts.reshape(-1).tolist()

    @staticmethod
    def invoke(
        image: Image | np.ndarray, normalized: bool = False, levels: int = 256
    ) -> list[float]:
        algorithm = Histogram()
        algorithm.levels = levels
        return algorithm.preprocess(image, normalized)
