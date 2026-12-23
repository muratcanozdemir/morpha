"""Volumes of rings of the spectrum after filtering with circles."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ...util.Tools import Tools
from ..frequential.FFT import FFT
from ..mm.gray.GClosing import GClosing
from ..mm.gray.GOpening import GOpening


class MultiCircleFFTCovariance(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.step: int = UNSET
        self.howManyCircles: int = UNSET
        self.inputFields = "input,len,step,howManyCircles"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("length", self.len, 1)
        requireAtLeast("step", self.step, 1)
        requireAtLeast("howManyCircles", self.howManyCircles, 1)
        cdim = self.input.getCDim()
        size = self.len * self.howManyCircles * 2
        self.output = [0.0] * size
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        originalValues = [0.0] * self.howManyCircles

        fft: list[DoubleImage] = FFT.invoke(self.input, True, 2)
        for j in range(self.howManyCircles):
            originalValues[j] = Tools.circularVolume(fft[0], 0, j, self.howManyCircles)

        for i in range(1, self.len + 1):
            se = FlatSE.circle((i - 1) * self.step + 1)

            tmp = GOpening.invoke(self.input, se)

            fft = FFT.invoke(tmp, True, 2)
            for j in range(self.howManyCircles):
                self.output[(i - 1) * self.howManyCircles + j] = fdiv(
                    Tools.circularVolume(fft[0], 0, j, self.howManyCircles), originalValues[j]
                )

            tmp = GClosing.invoke(self.input, se)

            fft = FFT.invoke(tmp, True, 2)
            for j in range(self.howManyCircles):
                self.output[self.howManyCircles * self.len + (i - 1) * self.howManyCircles + j] = (
                    fdiv(Tools.circularVolume(fft[0], 0, j, self.howManyCircles), originalValues[j])
                )

    @staticmethod
    def invoke(
        image: Image | np.ndarray, length: int, step: int, howManyCircles: int
    ) -> list[float]:
        requireForeground(image)
        return MultiCircleFFTCovariance().preprocess(image, length, step, howManyCircles)
