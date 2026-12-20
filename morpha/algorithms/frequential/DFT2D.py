"""2-D discrete Fourier transform: real part, imaginary part and magnitude. ``shifted`` centres
the magnitude.
"""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class DFT2D(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.shifted: bool | None = None
        self.output: list[DoubleImage] | None = None
        self.inputFields = "input, shifted"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() > 1:
            raise GlobalException("Only single-channel images are supported")
        spectrum = np.fft.fft2(
            self.input.getDoubleArray().reshape(self.input.getYDim(), self.input.getXDim()),
            norm="ortho",
        )
        parts = [spectrum.real, spectrum.imag, np.abs(spectrum)]
        if self.shifted:
            parts[2] = np.fft.fftshift(parts[2])
        self.output = []
        for part in parts:
            image = DoubleImage(self.input, False)
            image.setDoubleArray(part.reshape(-1))
            self.output.append(image)

    @staticmethod
    def invoke(image: Image, shifted: bool) -> list[DoubleImage]:
        return DFT2D().preprocess(image, shifted)
