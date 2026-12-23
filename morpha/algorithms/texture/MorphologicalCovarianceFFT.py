"""Morphological covariance of the Fourier magnitude, in four orientations."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import Point, fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ...util.Tools import Tools
from ..frequential.FFT import FFT
from ..mm.gray.GErosion import GErosion
from ._background import erodeOnBackground


class MorphologicalCovarianceFFT(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.inputFields = "input,len"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("length", self.len, 1)
        cdim = self.input.getCDim()
        size = self.len * 4 * cdim
        self.output = [0.0] * size

        originalVolumes = [0.0] * cdim
        for c in range(cdim):
            fft: list[DoubleImage] = FFT.invoke(self.input.getChannel(c), False, 2)
            originalVolumes[c] = Tools.volume(fft[0], 0)

        for i in range(1, self.len + 1):
            side = i * 2 + 1

            se = FlatSE(1, side, Point(0, i))
            se.setXYBoolean(0, 0, True)
            se.setXYBoolean(0, side - 1, True)

            tmp = erodeOnBackground(GErosion, self.input, se, i)

            for c in range(cdim):
                fft = FFT.invoke(tmp.getChannel(c), False, 2)
                self.output[c * 4 * self.len + i - 1] = fdiv(
                    Tools.volume(fft[0], 0), originalVolumes[c]
                )

            se = FlatSE(side, side, Point(i, i))
            se.setXYBoolean(0, 0, True)
            se.setXYBoolean(side - 1, side - 1, True)

            tmp = erodeOnBackground(GErosion, self.input, se, i)

            for c in range(cdim):
                fft = FFT.invoke(tmp.getChannel(c), False, 2)
                self.output[c * 4 * self.len + self.len + i - 1] = fdiv(
                    Tools.volume(fft[0], 0), originalVolumes[c]
                )

            se = FlatSE(side, 1, Point(i, 0))
            se.setXYBoolean(0, 0, True)
            se.setXYBoolean(side - 1, 0, True)

            tmp = erodeOnBackground(GErosion, self.input, se, i)

            for c in range(cdim):
                fft = FFT.invoke(tmp.getChannel(c), False, 2)
                self.output[c * 4 * self.len + 2 * self.len + i - 1] = fdiv(
                    Tools.volume(fft[0], 0), originalVolumes[c]
                )

            se = FlatSE(side, side, Point(i, i))
            se.setXYBoolean(side - 1, 0, True)
            se.setXYBoolean(0, side - 1, True)

            tmp = erodeOnBackground(GErosion, self.input, se, i)

            for c in range(cdim):
                fft = FFT.invoke(tmp.getChannel(c), False, 2)
                self.output[c * 4 * self.len + 3 * self.len + i - 1] = fdiv(
                    Tools.volume(fft[0], 0), originalVolumes[c]
                )

    @staticmethod
    def invoke(image: Image | np.ndarray, length: int) -> list[float]:
        requireForeground(image)
        return MorphologicalCovarianceFFT().preprocess(image, length)
