"""Population standard deviation of a mono-channel image."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from .Mean import Mean


class SDev(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        mean = Mean.invoke(self.input)

        size = self.input.getSize()
        diff = self.input.getDoubleArray() - mean
        sqdiff = diff * diff
        sdev = float(np.cumsum(sqdiff)[-1]) if size else 0.0
        self.output = math.sqrt(sdev / size)

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        return SDev().preprocess(img)
