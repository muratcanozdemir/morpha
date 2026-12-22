"""Fraction of contour points in each of ``slides`` rings about the centroid."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireAtLeast
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import boundary, centroidDistances


class ContourPointDistributionHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.slides: int = UNSET
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        requireAtLeast("slides", self.slides, 1)
        distances = centroidDistances(self.input, boundary(self.input))
        self.output = [0.0] * self.slides
        if not distances.size:
            return
        # The outermost edge is the radius itself: radius * slides / slides may round below it.
        radius = float(distances.max())
        edges = [radius * i / self.slides for i in range(1, self.slides)] + [radius]
        rings = np.searchsorted(edges, distances, side="left")
        self.output = (np.bincount(rings, minlength=self.slides) / distances.size).tolist()

    @staticmethod
    def invoke(img: Image | np.ndarray, slides: int) -> list[float]:
        return ContourPointDistributionHistogram().preprocess(img, slides)
