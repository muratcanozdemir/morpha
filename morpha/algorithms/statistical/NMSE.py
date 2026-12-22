"""Normalised mean squared error ``|original - filtered|^2 / |original|^2``."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class NMSE(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.filtered: Image = UNSET
        self.original: Image = UNSET
        self.inputFields = "original, filtered"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.original.hasSameDimensionsAs(self.filtered):
            raise GlobalException("The arguments must have the same dimensions")
        original = self.original.getDoubleArray()
        error = original - self.filtered.getDoubleArray()
        # Sequential sums: a BLAS dot product differs in the last bit between CPUs.
        self.output = fdiv(
            float(np.cumsum(error * error)[-1]), float(np.cumsum(original * original)[-1])
        )

    @staticmethod
    def invoke(original: Image | np.ndarray, filtered: Image | np.ndarray) -> float:
        requireForeground(original)
        return NMSE().preprocess(original, filtered)
