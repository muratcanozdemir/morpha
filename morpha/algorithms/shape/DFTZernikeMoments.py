"""Zernike moments of the Fourier magnitude spectrum."""

from __future__ import annotations

from ..._validate import requireForeground
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..frequential.FFT import FFT
from ..histogram.ContrastStretch import ContrastStretch
from .ZernikeMoments import ZernikeMoments


class DFTZernikeMoments(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.n: int | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        spectrum = ContrastStretch.invoke(FFT.invoke(self.input, True, 2)[0])
        self.output = ZernikeMoments.invoke(spectrum)

    @staticmethod
    def invoke(img: Image) -> list[float]:
        requireForeground(img)
        return DFTZernikeMoments().preprocess(img)
