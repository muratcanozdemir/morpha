"""Disk granulometry of a spatial moment of the Fourier magnitude."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...Image import Image
from ..frequential.FFT import FFT
from ._discs import discClosing, discOpening
from ..statistical.SpatialMoment import SpatialMoment


class SpatialCircularGranulometryFFT(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.step: int = UNSET
        self.momentX: int = UNSET
        self.momentY: int = UNSET
        self.inputFields = "input,len,step,momentX,momentY"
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
            radius = (i - 1) * self.step + 1

            tmp = discOpening(self.input, radius)
            for c in range(cdim):
                self.output[c * self.len * 2 + i - 1] = fdiv(
                    self._valuation(tmp, c), originalValues[c]
                )

            tmp = discClosing(self.input, radius)
            for c in range(cdim):
                self.output[c * self.len * 2 + self.len + i - 1] = fdiv(
                    self._valuation(tmp, c), originalValues[c]
                )

    def _valuation(self, img: Image, channel: int) -> float:
        fft: list[DoubleImage] = FFT.invoke(img.getChannel(channel), False, 2)
        return SpatialMoment().preprocess(fft[0], self.momentX, self.momentY)[0]

    @staticmethod
    def invoke(
        image: Image | np.ndarray, length: int, step: int, momentX: int, momentY: int
    ) -> list[float]:
        requireForeground(image)
        return SpatialCircularGranulometryFFT().preprocess(image, length, step, momentX, momentY)
