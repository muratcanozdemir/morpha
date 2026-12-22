"""Centroid-to-contour distance sampled at ``length`` equally spaced contour positions."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import boundary, centroidDistances


class CentroidContourDistance(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.length: int = UNSET
        self.inputFields = "input, length"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        distances = centroidDistances(self.input, boundary(self.input))
        if not distances.size or self.length < 1:
            raise GlobalException("Empty shape or non-positive length")
        # ``length`` samples equally spaced along the closed contour.
        positions = np.arange(self.length) * distances.size / self.length
        self.output = np.interp(
            positions, np.arange(distances.size), distances, period=distances.size
        ).tolist()

    @staticmethod
    def invoke(img: Image | np.ndarray, length: int) -> list[float]:
        return CentroidContourDistance().preprocess(img, length)
