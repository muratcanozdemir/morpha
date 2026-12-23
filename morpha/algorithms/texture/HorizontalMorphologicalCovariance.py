"""Ratios of a valuation after openings and closings with horizontal point pairs."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import Point, fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ...util.Tools import Tools
from ..frequential.FFT import FFT
from ..mm.gray.GClosing import GClosing
from ..mm.gray.GOpening import GOpening
from ..statistical.InvariantMoment import InvariantMoment
from ..statistical.Kurtosis import Kurtosis
from ..statistical.Skewness import Skewness
from ..statistical.Variance import Variance

VOLUME = 0
FOURIER_VOLUME = 1
MOMENT1 = 2
FOURIER_MOMENT1 = 3
LOCATIONS = 4
VARIANCE = 5
SKEWNESS = 6
KURTOSIS = 7
FOURIER_VARIANCE = 8
FOURIER_KURTOSIS = 9


class HorizontalMorphologicalCovariance(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.valuation: int = UNSET
        self.inputFields = "input,len,valuation"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("length", self.len, 1)
        size = 2 * self.len
        self.output = [0.0] * size
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")

        originalValue = self._valuation(self.input)
        for i in range(1, self.len + 1):
            side = i * 2 + 1

            se = FlatSE(side, 1, Point(i, 0))
            se.setXYBoolean(0, 0, True)
            se.setXYBoolean(side - 1, 0, True)

            tmp = GOpening.invoke(self.input, se)

            self.output[i - 1] = fdiv(self._valuation(tmp), originalValue)

            tmp = GClosing.invoke(self.input, se)

            self.output[self.len + i - 1] = fdiv(self._valuation(tmp), originalValue)

    def _valuation(self, img: Image) -> float:
        if self.valuation == VOLUME:
            return Tools.volume(img, 0)
        if self.valuation == VARIANCE:
            return Variance.invoke(img)
        if self.valuation == SKEWNESS:
            return Skewness().preprocess(img)
        if self.valuation == KURTOSIS:
            return Kurtosis().preprocess(img)
        if self.valuation == FOURIER_VARIANCE:
            fft: list[DoubleImage] = FFT.invoke(img.getChannel(0), False, 2)
            return Variance.invoke(fft[0])
        if self.valuation == FOURIER_KURTOSIS:
            fft = FFT.invoke(img.getChannel(0), False, 2)
            return Kurtosis().preprocess(fft[0])
        if self.valuation == MOMENT1:
            return InvariantMoment().preprocess(img, 1)[0]
        if self.valuation == FOURIER_VOLUME:
            fft = FFT.invoke(img, True, 2)
            return Tools.volume(fft[0], 0)
        if self.valuation == FOURIER_MOMENT1:
            fft = FFT.invoke(img, True, 2)
            return InvariantMoment().preprocess(fft[0], 1)[0]
        if self.valuation == LOCATIONS:
            if img is None or img is self.input:
                return float(self.input.getXDim() * self.input.getYDim())
            counter = Tools.numberOfDifferentPixels(self.input, img)
            return float(counter)
        raise GlobalException("Invalid valuation type")

    @staticmethod
    def invoke(image: Image | np.ndarray, length: int, valuation: int) -> list[float]:
        requireForeground(image)
        return HorizontalMorphologicalCovariance().preprocess(image, length, valuation)
