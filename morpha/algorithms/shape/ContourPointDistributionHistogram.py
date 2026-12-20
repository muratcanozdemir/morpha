"""Fraction of contour points in each of ``slides`` rings about the centroid."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import boundary, centroidDistances


class ContourPointDistributionHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.slides: int | None = None
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only monochannel images for now...")
        distances = centroidDistances(self.input, boundary(self.input))
        self.output = [0.0] * self.slides
        if not distances.size:
            return
        radius = float(distances.max())
        for i in range(self.slides):
            inner = radius * i / self.slides
            outer = radius * (i + 1) / self.slides
            ring = (distances > inner) & (distances <= outer)
            if i == 0:
                ring = distances <= outer
            self.output[i] = float(np.count_nonzero(ring)) / distances.size

    @staticmethod
    def invoke(img: Image, slides: int) -> list[float]:
        return ContourPointDistributionHistogram().preprocess(img, slides)
