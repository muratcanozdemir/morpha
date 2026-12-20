"""Fourier magnitude of the polar resampling of the Fourier magnitude."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..frequential.FFT import FFT
from ..geometric.ToPolar import ToPolar


class FPFT(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        if self.input.getXDim() * self.input.getYDim() < 2:
            raise GlobalException("The image is too small for a polar Fourier transform")
        magnitude = FFT.invoke(self.input, True, 2)[0]
        magnitude.setDoubleArray(np.clip(magnitude.getDoubleArray(), 0.0, 1.0))
        self.output = FFT.invoke(ToPolar.invoke(magnitude), True, 2)[0]
        self.output.setDoubleArray(np.clip(self.output.getDoubleArray(), 0.0, 1.0))

    @staticmethod
    def invoke(img: Image) -> Image:
        return FPFT().preprocess(img)
