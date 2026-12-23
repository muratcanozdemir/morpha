"""Segment granulometry of a valuation or spatial moment."""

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
from ..statistical.InvariantMoment import InvariantMoment
from ..statistical.SpatialMoment import SpatialMoment

VOLUME = 0
FOURIER_VOLUME = 1
MOMENT1 = 2
FOURIER_MOMENT1 = 3
MOMENT = 4


class SpatialLineGranulometry(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.valuation: int = UNSET
        self.momentx: int = 0
        self.momenty: int = 0
        self.inputFields = "input,len,valuation,momentx,momenty"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("length", self.len, 1)
        cdim = self.input.getCDim()
        size = self.len * cdim * 2
        self.output = [0.0] * size

        originalValues = [0.0] * cdim
        for c in range(cdim):
            originalValues[c] = self._valuation(self.input, c)

        for i in range(1, self.len + 1):
            se = FlatSE.hLine(i * 2 + 1)

            tmp = GOpening.invoke(self.input, se)
            for c in range(cdim):
                self.output[c * self.len * 2 + i - 1] = fdiv(
                    self._valuation(tmp, c), originalValues[c]
                )

            tmp = GClosing.invoke(self.input, se)
            for c in range(cdim):
                self.output[c * self.len * 2 + self.len + i - 1] = fdiv(
                    self._valuation(tmp, c), originalValues[c]
                )

    def _valuation(self, img: Image, channel: int) -> float:
        img, channel = img.getChannel(channel), 0
        if self.valuation == VOLUME:
            return Tools.volume(img, channel)
        if self.valuation == FOURIER_VOLUME:
            fft: list[DoubleImage] = FFT.invoke(img.getChannel(channel), False, 2)
            return Tools.volume(fft[0], 0)
        if self.valuation == MOMENT1:
            return InvariantMoment().preprocess(img, 1)[0]
        if self.valuation == FOURIER_MOMENT1:
            fft = FFT.invoke(img, True, 2)
            return InvariantMoment().preprocess(fft[0], 1)[0]
        if self.valuation == MOMENT:
            return SpatialMoment().preprocess(img.getChannel(channel), self.momentx, self.momenty)[
                0
            ]
        raise GlobalException("Invalid valuation type")

    @staticmethod
    def invoke(
        image: Image | np.ndarray, length: int, valuation: int, momentx: int = 0, momenty: int = 0
    ) -> list[float]:
        requireForeground(image)
        return SpatialLineGranulometry().preprocess(image, length, valuation, momentx, momenty)
