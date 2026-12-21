"""Otsu's threshold, as a grey level.

References:

- Otsu (1979), https://doi.org/10.1109/TSMC.1979.4310076
"""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..histogram.Histogram import Histogram


class Otsu(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.output: int | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        counts = np.asarray(Histogram.invoke(self.input, False, self.levels))
        below = np.cumsum(counts)[:-1]
        belowSum = np.cumsum(counts * np.arange(self.levels))
        total, above = belowSum[-1], counts.sum() - below
        belowSum = belowSum[:-1]

        # Between-class variance when the classes split before each level from 1 up.
        both = (below != 0) & (above != 0)
        difference = np.zeros(self.levels - 1)
        difference[both] = belowSum[both] / below[both] - (total - belowSum[both]) / above[both]
        variances = below * above * difference * difference
        self.output = int(np.argmax(variances)) + 1

    @staticmethod
    def invoke(input: Image, levels: int = 256) -> int:
        algorithm = Otsu()
        algorithm.levels = levels
        return algorithm.preprocess(input)
