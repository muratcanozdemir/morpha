"""Normalised mean squared error ``|original - filtered|^2 / |original|^2``."""

from __future__ import annotations

import numpy as np

from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class NMSE(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float | None = None
        self.filtered: Image | None = None
        self.original: Image | None = None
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
    def invoke(original: Image, filtered: Image) -> float:
        requireForeground(original)
        return NMSE().preprocess(original, filtered)
