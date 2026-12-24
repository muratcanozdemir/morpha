"""Inverse of ``DFT2D``; takes the unshifted real and imaginary parts."""

from __future__ import annotations

import numpy as np

from typing import overload
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class IDFT2D(Algorithm):
    def __init__(self):
        super().__init__()
        self.real: DoubleImage = UNSET
        self.imag: DoubleImage = UNSET
        self.output: Image = UNSET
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

    @overload
    @staticmethod
    def invoke(real: DoubleImage, imag: DoubleImage) -> Image: ...
    @overload
    @staticmethod
    def invoke(real: np.ndarray, imag: np.ndarray) -> np.ndarray: ...
    @staticmethod
    def invoke(
        real: DoubleImage | np.ndarray, imag: DoubleImage | np.ndarray
    ) -> Image | np.ndarray:
        return IDFT2D().preprocess(real, imag)
