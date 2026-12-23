"""Ratios of a valuation after area openings and closings of increasing size.

References:

- Breen and Jones (1996), https://doi.org/10.1006/cviu.1996.0066
"""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ..frequential.FFT import FFT
from ..mm.gray.connected.GAreaClosing import GAreaClosing
from ..mm.gray.connected.GAreaOpening import GAreaOpening
from ..statistical.InvariantMoment import InvariantMoment
from ..statistical.Kurtosis import Kurtosis
from ..statistical.Skewness import Skewness
from ..statistical.Variance import Variance

VOLUME = 0
FOURIER_VOLUME = 1
FOURIER_VARIANCE = 2
MOMENT1 = 3
FOURIER_MOMENT1 = 4
VARIANCE = 5
SKEWNESS = 6
KURTOSIS = 7
FOURIER_KURTOSIS = 8
MOMENT2 = 9


class AreaGranulometry(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.step: int = UNSET
        self.valuation: int = UNSET
        self.inputFields = "input,len,step,valuation"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("length", self.len, 1)
        requireAtLeast("step", self.step, 1)
        cdim = self.input.getCDim()
        size = self.len * cdim * 2
        self.output = [0.0] * size

        originalValues = [0.0] * cdim
        for c in range(cdim):
            originalValues[c] = self._valuation(self.input, c)

        for i in range(1, self.len + 1):
            tmp = GAreaOpening.invoke(self.input, i * self.step)
            for c in range(cdim):
                self.output[c * self.len * 2 + i - 1] = fdiv(
                    self._valuation(tmp, c), originalValues[c]
                )

            tmp = GAreaClosing.invoke(self.input, i * self.step)
            for c in range(cdim):
                self.output[c * self.len * 2 + self.len + i - 1] = fdiv(
                    self._valuation(tmp, c), originalValues[c]
                )

    def _valuation(self, img: Image, channel: int) -> float:
        img, channel = img.getChannel(channel), 0
        if self.valuation == VOLUME:
            return Tools.volume(img, channel)
        if self.valuation == VARIANCE:
            return Variance.invoke(img)
        if self.valuation == SKEWNESS:
            return Skewness().preprocess(img)
        if self.valuation == KURTOSIS:
            return Kurtosis().preprocess(img)
        if self.valuation == FOURIER_VARIANCE:
            fft: list[DoubleImage] = FFT.invoke(img.getChannel(channel), False, 2)
            return Variance.invoke(fft[0])
        if self.valuation == FOURIER_KURTOSIS:
            fft = FFT.invoke(img.getChannel(channel), False, 2)
            return Kurtosis().preprocess(fft[0])
        if self.valuation == FOURIER_VOLUME:
            fft = FFT.invoke(img.getChannel(channel), False, 2)
            return Tools.volume(fft[0], 0)
        if self.valuation == MOMENT1:
            return InvariantMoment().preprocess(img, 1)[0]
        if self.valuation == MOMENT2:
            return InvariantMoment().preprocess(img, 2)[0]
        if self.valuation == FOURIER_MOMENT1:
            fft = FFT.invoke(img, True, 2)
            return InvariantMoment().preprocess(fft[0], 1)[0]
        raise GlobalException("Invalid valuation type")

    @staticmethod
    def invoke(image: Image | np.ndarray, length: int, step: int, valuation: int) -> list[float]:
        requireForeground(image)
        return AreaGranulometry().preprocess(image, length, step, valuation)
