"""Histogram of the angles between consecutive key points sampled along the contour."""

from __future__ import annotations

import math

import numpy as np
from ..._typing import UNSET
from ..._numerics import Point
from ..._validate import requireAtLeast
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ._util import boundary


class AngleCodeHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.bins: int = UNSET
        self.fractionOfPerimeter: float = UNSET
        self.inputFields = "input, bins, fractionOfPerimeter"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        requireAtLeast("bins", self.bins, 1)
        points = [Point(x, y) for x, y in boundary(self.input)]
        if not math.isfinite(self.fractionOfPerimeter):
            raise GlobalException("fractionOfPerimeter must be a finite number")
        requireAtLeast("fractionOfPerimeter", self.fractionOfPerimeter, 0)
        # Every point is the most there is to take, whatever the fraction.
        wanted = int(min(self.fractionOfPerimeter, 1.0) * len(points))
        step = max(len(points) // wanted, 1) if wanted > 0 else len(points) + 1
        keys = points[::step]
        self.output = [0.0] * self.bins
        for i in range(len(keys)):
            a, b, c = (keys[(i + k) % len(keys)] for k in range(3))
            if (b.x, b.y) in ((a.x, a.y), (c.x, c.y)):
                raise GlobalException("The contour is too short to measure angles on")
            angle = Tools.getAngleABC(a, b, c)
            # Equal bins over [-180, 180] degrees, the last one closed.
            self.output[int(min((angle + 180) * self.bins // 360, self.bins - 1))] += 1.0
        self.output = [v / max(len(keys), 1) for v in self.output]

    @staticmethod
    def invoke(img: Image | np.ndarray, bins: int, fractionOfPerimeter: float) -> list[float]:
        return AngleCodeHistogram().preprocess(img, bins, fractionOfPerimeter)
