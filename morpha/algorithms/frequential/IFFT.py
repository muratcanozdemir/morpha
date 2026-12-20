"""Inverse of ``FFT``; takes the unshifted real and imaginary parts."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class IFFT(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.real: DoubleImage | None = None
        self.imag: DoubleImage | None = None
        self.inputFields = "real, imag"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.real.getCDim() != 1 or not self.real.hasSameDimensionsAs(self.imag):
            raise GlobalException("The real and imaginary parts must be mono-channel, same size")
        shape = (self.real.getYDim(), self.real.getXDim())
        spectrum = self.real.getDoubleArray().reshape(shape) + 1j * (
            self.imag.getDoubleArray().reshape(shape)
        )
        self.output = DoubleImage(self.real, False)
        self.output.setDoubleArray(np.fft.ifft2(spectrum, norm="ortho").real.reshape(-1))

    @staticmethod
    def invoke(real: DoubleImage, imag: DoubleImage) -> Image:
        return IFFT().preprocess(real, imag)
