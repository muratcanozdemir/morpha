"""Fourth standardised moment (not excess kurtosis)."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import det_pow, fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from .Mean import Mean


class Kurtosis(Algorithm):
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
        sq = diff * diff
        cube = sq * diff
        quart = cube * diff
        if size:
            s1 = float(np.cumsum(quart)[-1])
            s2 = float(np.cumsum(sq)[-1])
        else:
            s1 = 0.0
            s2 = 0.0

        s1 /= size
        s2 /= size

        self.output = fdiv(s1, det_pow(s2, 2.0))

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        requireForeground(img)
        return Kurtosis().preprocess(img)
