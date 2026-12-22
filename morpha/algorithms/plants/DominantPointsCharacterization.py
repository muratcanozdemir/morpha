"""Histogram of pairwise distances between dominant contour points."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast
from ..._numerics import fdiv, trunc_int32
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Distance import Distance
from ..shape.DominantPointsDetection import DominantPointsDetection


class DominantPointsCharacterization(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.bins: int = UNSET
        self.inputFields = "input, bins"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")

        requireAtLeast("bins", self.bins, 1)
        domPoints = DominantPointsDetection.invoke(self.input, 20.0)

        distances: list[float] = []

        maxDist = 0.0
        for i in range(len(domPoints)):
            for j in range(len(domPoints)):
                if i != j:
                    dist = Distance.EuclideanDistance(domPoints[i], domPoints[j])
                    distances.append(dist)
                    if dist > maxDist:
                        maxDist = dist

        self.output = [0.0] * self.bins
        for d in distances:
            bin_ = trunc_int32(fdiv(d, maxDist) * self.bins)
            if bin_ == self.bins:
                bin_ -= 1
            self.output[bin_] += 1.0

        for i in range(len(self.output)):
            self.output[i] /= max(len(distances), 1)

    @staticmethod
    def invoke(img: Image | np.ndarray, bins: int) -> list[float]:
        return DominantPointsCharacterization().preprocess(img, bins)
