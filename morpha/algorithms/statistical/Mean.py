"""Mean of a mono-channel image."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class Mean(Algorithm):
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

        size = self.input.getSize()
        arr = self.input.getDoubleArray()
        total = float(np.cumsum(arr)[-1]) if size else 0.0
        self.output = total / size

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        return Mean().preprocess(img)
