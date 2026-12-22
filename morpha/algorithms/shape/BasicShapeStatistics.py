"""Minimum, maximum, median and variance of the centroid-to-contour distance."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import boundary, centroidDistances


class BasicShapeStatistics(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        distances = np.sort(centroidDistances(self.input, boundary(self.input)))
        if not distances.size:
            raise GlobalException("Empty shape")
        self.output = [
            float(distances[0]),
            float(distances[-1]),
            float(distances[distances.size // 2]),
            float(distances.var()),
        ]

    @staticmethod
    def invoke(img: Image | np.ndarray) -> list[float]:
        return BasicShapeStatistics().preprocess(img)
