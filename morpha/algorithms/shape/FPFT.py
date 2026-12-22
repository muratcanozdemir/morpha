"""Fourier magnitude of the polar resampling of the Fourier magnitude."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..frequential.FFT import FFT
from ..geometric.ToPolar import ToPolar


class FPFT(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        if self.input.getXDim() * self.input.getYDim() < 2:
            raise GlobalException("The image is too small for a polar Fourier transform")
        magnitude = FFT.invoke(self.input, True, 2)[0]
        self.output = FFT.invoke(ToPolar.invoke(magnitude), True, 2)[0]

    @staticmethod
    def invoke(img: AnyImage) -> AnyImage:
        return FPFT().preprocess(img)
