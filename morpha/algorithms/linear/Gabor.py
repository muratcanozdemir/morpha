"""Gabor filtering with one kernel summed over the given orientations."""

from __future__ import annotations

import math

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point, det_cos, det_exp, det_log, det_pow, det_sin
from ..._validate import requireAtLeast
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import NonFlatSE
from ..histogram.ContrastStretch import ContrastStretch
from .Convolution import Convolution

# Deprecated: nothing here reads these constants; use your own.
DEFAULT_ORIENTATIONS = [0.0]
DEFAULT_WAVE_LENGTH = 1.0
DEFAULT_PHASE_OFFSET = 0.0
DEFAULT_ASPECT_RATIO = 0.5
DEFAULT_BANDWIDTH = 1.0
DEFAULT_WIDTH = 3
DEFAULT_HEIGHT = 3
MIN_ASPECT_RATIO = 0.0
MAX_ASPECT_RATIO = 1.0


class Gabor(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.orientations: list[float] = UNSET
        self.waveLength: float = UNSET
        self.phaseOffset: float = UNSET
        self.aspectRatio: float = UNSET
        self.bandwidth: float = UNSET
        self.width: int = UNSET
        self.height: int = UNSET
        self.output: Image = UNSET
        self.inputFields = (
            "input, waveLength, orientations, phaseOffset, aspectRatio, bandwidth, width, height"
        )
        self.outputFields = "output"

    @staticmethod
    def _calculateSigma(waveLength: float, bandwidth: float) -> float:
        return (
            waveLength
            * math.sqrt(det_log(2.0) / 2.0)
            * (det_pow(2.0, bandwidth) + 1.0)
            / ((det_pow(2.0, bandwidth) - 1.0) * math.pi)
        )

    @staticmethod
    def _gaborFunction(
        x: float,
        y: float,
        sigma: float,
        aspectRatio: float,
        waveLength: float,
        phaseOffset: float,
    ) -> float:
        """Real part of the Gabor function: a Gaussian envelope times a cosine carrier."""
        envelope = det_exp(-(det_pow(x / sigma, 2.0) + det_pow(y * aspectRatio / sigma, 2.0)) / 2.0)
        return envelope * det_cos(math.tau * x / waveLength + phaseOffset)

    def getKernel(self) -> NonFlatSE:
        """The zero-mean filter, summed over ``orientations``."""
        sigma = self._calculateSigma(self.waveLength, self.bandwidth)
        cx, cy = self.width // 2, self.height // 2
        kernel = DoubleImage(self.width, self.height, 1)
        for i in range(self.width):
            for j in range(self.height):
                x, y = i - cx, j - cy
                d = 0.0
                for orientation in self.orientations:
                    x1 = x * det_cos(orientation) + y * det_sin(orientation)
                    y1 = -x * det_sin(orientation) + y * det_cos(orientation)
                    d += self._gaborFunction(
                        x1, y1, sigma, self.aspectRatio, self.waveLength, self.phaseOffset
                    )
                kernel.setXYDouble(i, j, d)
        values = kernel.getDoubleArray()
        kernel.setDoubleArray(values - values.mean())
        return NonFlatSE(Point(cx, cy), kernel)

    def execute(self) -> None:
        if not (self.waveLength > 0 and self.bandwidth > 0):
            raise GlobalException("The wavelength and bandwidth must be positive")
        requireAtLeast("width", self.width, 1)
        requireAtLeast("height", self.height, 1)
        self.output = Convolution.invoke(self.input, self.getKernel())
        self.output = ContrastStretch.invoke(self.output)

    @staticmethod
    def invoke(
        image: AnyImage,
        wavelength: float,
        orientations: list[float],
        phaseOffset: float,
        aspectRatio: float,
        bandwidth: float,
        width: int,
        height: int,
    ) -> AnyImage:
        return Gabor().preprocess(
            image, wavelength, orientations, phaseOffset, aspectRatio, bandwidth, width, height
        )
