"""First Fourier magnitudes of the centroid-to-contour distance signal."""

from __future__ import annotations

import numpy as np

from ..._validate import requireAtLeast
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import boundary, centroidDistances


class FourierDescriptor(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.coeffs: int | None = None
        self.inputFields = "input, coeffs"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        requireAtLeast("coeffs", self.coeffs, 0)
        distances = centroidDistances(self.input, boundary(self.input))
        spectrum = np.abs(np.fft.fft(distances, norm="ortho")) if distances.size else distances
        self.output = np.zeros(self.coeffs)
        self.output[: min(self.coeffs, spectrum.size)] = spectrum[: self.coeffs]

    @staticmethod
    def invoke(img: Image, coeffs: int) -> list[float]:
        return FourierDescriptor().preprocess(img, coeffs)
