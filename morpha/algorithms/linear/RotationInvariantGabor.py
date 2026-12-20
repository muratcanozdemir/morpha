"""Gabor filtering with orientations summed into one kernel, for use as a rotation-tolerant
feature.
"""

from __future__ import annotations

from ...Image import Image
from .Gabor import Gabor


class RotationInvariantGabor(Gabor):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.orientations: list[float] | None = None
        self.waveLength: float | None = None
        self.phaseOffset: float | None = None
        self.aspectRatio: float | None = None
        self.bandwidth: float | None = None
        self.width: int | None = None
        self.height: int | None = None
        self.output: Image | None = None
        self.inputFields = (
            "input, waveLength, orientations, phaseOffset, aspectRatio, bandwidth, width, height"
        )
        self.outputFields = "output"

    @staticmethod
    def invoke(
        image: Image,
        wavelength: float,
        orientations: list[float],
        phaseOffset: float,
        aspectRatio: float,
        bandwidth: float,
        width: int,
        height: int,
    ) -> Image:
        return RotationInvariantGabor().preprocess(
            image, wavelength, orientations, phaseOffset, aspectRatio, bandwidth, width, height
        )
