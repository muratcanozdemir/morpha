"""Normalised histogram of dominant orientations."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireNoNaN
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from .OrientationMap import OrientationMap


class OrientationHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.bins: int = UNSET
        self.maskSize: int = UNSET
        self._xdim: int = 0
        self._ydim: int = 0
        self.inputFields = "input, bins, maskSize"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("The input image must be grayscale")
        if self.bins < 1:
            raise GlobalException("Invalid bin value")

        requireNoNaN(self.input)
        self._xdim = self.input.getXDim()
        self._ydim = self.input.getYDim()

        size = self._xdim * self._ydim

        self.output = [0.0] * self.bins

        self.input = OrientationMap.invoke(self.input, self.maskSize)
        orientation = self.input.getDoubleArray()
        orientation = np.where(orientation == 1.0, orientation - 1.0e-8, orientation)

        idx = np.floor(orientation * self.bins).astype(np.int64)
        if idx.size and int(idx.max()) >= self.bins:
            raise IndexError("list index out of range")
        counts = np.bincount(idx, minlength=self.bins)
        for i in range(self.bins):
            self.output[i] = float(counts[i])

        for i in range(len(self.output)):
            self.output[i] /= size

    @staticmethod
    def invoke(image: Image | np.ndarray, bins: int, maskSize: int) -> list[float]:
        return OrientationHistogram().preprocess(image, bins, maskSize)
