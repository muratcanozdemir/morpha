"""Zernike moments of the Fourier magnitude spectrum."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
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
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        spectrum = ContrastStretch.invoke(FFT.invoke(self.input, True, 2)[0])
        self.output = ZernikeMoments.invoke(spectrum)

    @staticmethod
    def invoke(img: Image | np.ndarray) -> list[float]:
        requireForeground(img)
        return DFTZernikeMoments().preprocess(img)
