"""2-D fast Fourier transform of a mono-channel image. ``outputType`` selects the returned parts;
``shifted`` puts the zero frequency at the centre.
"""

from __future__ import annotations

import numpy as np

from typing import overload
from ..._typing import UNSET
from ..._numerics import det_atan2_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image

REAL = 0
REAL_IMAG = 1
MAG = 2
MAG_PHASE = 3


class FFT(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[DoubleImage] = UNSET
        self.input: Image = UNSET
        self.shifted: bool = UNSET
        self.outputType: int = UNSET
        self.inputFields = "input, shifted, outputType"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        if self.outputType not in (REAL, REAL_IMAG, MAG, MAG_PHASE):
            raise GlobalException("Invalid output type")
        pixels = self.input.getDoubleArray().reshape(self.input.getYDim(), self.input.getXDim())
        spectrum = np.fft.fft2(pixels, norm="ortho")
        if self.shifted:
            spectrum = np.fft.fftshift(spectrum)
        if self.outputType == REAL:
            parts = [spectrum.real]
        elif self.outputType == REAL_IMAG:
            parts = [spectrum.real, spectrum.imag]
        elif self.outputType == MAG:
            parts = [np.abs(spectrum)]
        else:
            parts = [np.abs(spectrum), det_atan2_arr(spectrum.imag, spectrum.real)]
        self.output = []
        for part in parts:
            image = DoubleImage(self.input, False)
            image.setDoubleArray(part.reshape(-1))
            self.output.append(image)

    @overload
    @staticmethod
    def invoke(image: Image, shifted: bool, outputType: int) -> list[DoubleImage]: ...
    @overload
    @staticmethod
    def invoke(image: np.ndarray, shifted: bool, outputType: int) -> list[np.ndarray]: ...
    @staticmethod
    def invoke(
        image: Image | np.ndarray, shifted: bool, outputType: int
    ) -> list[DoubleImage] | list[np.ndarray]:
        return FFT().preprocess(image, shifted, outputType)
