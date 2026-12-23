"""32-bin histograms of openings and closings at eight scales."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ..histogram.CustomHistogram import CustomHistogram
from ..mm.gray.GClosing import GClosing
from ..mm.gray.GOpening import GOpening

BINS = 32
SCALES = 8


class MultiResolutionHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        self.output = [0.0] * (2 * SCALES * BINS)
        requireByteRange(self.input)
        # A ByteImage whatever the input: a BooleanImage could not hold the reduced levels.
        tmp = ByteImage(self.input.getXDim(), self.input.getYDim(), 1)
        tmp.setByteArray(self.input.getByteArray() // 8)

        for i in range(1, SCALES + 1):
            se = FlatSE.circle((i - 1) * 2 + 1)

            tmp2 = GOpening.invoke(tmp, se)

            histo = CustomHistogram.invoke(tmp2, True, BINS)
            for j in range(len(histo)):
                self.output[(i - 1) * BINS + j] = histo[j]

            tmp2 = GClosing.invoke(tmp, se)

            histo = CustomHistogram.invoke(tmp2, True, BINS)
            for j in range(len(histo)):
                self.output[SCALES * BINS + (i - 1) * BINS + j] = histo[j]

    @staticmethod
    def invoke(image: Image | np.ndarray) -> list[float]:
        return MultiResolutionHistogram().preprocess(image)
