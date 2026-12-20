"""Mean of a mono-channel image."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class Mean(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Sorry, only grayscale images for now...")

        size = self.input.getSize()
        arr = self.input.getDoubleArray()
        total = float(np.cumsum(arr)[-1]) if size else 0.0
        self.output = total / size

    @staticmethod
    def invoke(img: Image) -> float:
        return Mean().preprocess(img)
